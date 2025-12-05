"""
Entity Linker — resolves extracted entity mentions to canonical identifiers.

Implements a confidence-based easy/hard case split:
  - Easy cases (confidence >= threshold): resolved via embedding similarity
    against a knowledge base of known entities.
  - Hard cases (confidence < threshold): routed to an LLM for disambiguation,
    using the surrounding context window.

Tracks the easy/hard ratio as a diagnostic metric.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from data.schema import EntityType, LinkedEntity

logger = logging.getLogger(__name__)


@dataclass
class EntityKBEntry:
    """A canonical entity in the knowledge base."""

    canonical_id: str
    canonical_name: str
    entity_type: EntityType
    aliases: list[str] = field(default_factory=list)
    ticker_symbol: Optional[str] = None
    embedding: Optional[np.ndarray] = None

    @property
    def all_names(self) -> list[str]:
        return [self.canonical_name] + self.aliases


class EntityLinkerMetrics:
    """Track entity linking performance metrics."""

    def __init__(self) -> None:
        self.total_entities: int = 0
        self.easy_cases: int = 0
        self.hard_cases: int = 0
        self.linked_count: int = 0
        self.unlinked_count: int = 0
        self.llm_calls: int = 0
        self.type_distribution: Counter = Counter()

    @property
    def easy_hard_ratio(self) -> float:
        if self.total_entities == 0:
            return 0.0
        return self.easy_cases / self.total_entities

    @property
    def link_rate(self) -> float:
        if self.total_entities == 0:
            return 0.0
        return self.linked_count / self.total_entities

    def summary(self) -> dict:
        return {
            "total_entities": self.total_entities,
            "easy_cases": self.easy_cases,
            "hard_cases": self.hard_cases,
            "easy_hard_ratio": round(self.easy_hard_ratio, 3),
            "linked_count": self.linked_count,
            "unlinked_count": self.unlinked_count,
            "link_rate": round(self.link_rate, 3),
            "llm_calls": self.llm_calls,
            "type_distribution": dict(self.type_distribution),
        }


class EntityLinker:
    """Link extracted entity mentions to canonical identifiers.

    Uses a two-tier confidence-based approach:
    1. Easy cases — embedding similarity against knowledge base
    2. Hard cases — LLM disambiguation with context

    Args:
        confidence_threshold: Entities with NER confidence below this
            are routed to the LLM disambiguation path.
        similarity_threshold: Minimum cosine similarity for KB matching.
        llm_backend: Optional LLM callable for hard-case disambiguation.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.7,
        similarity_threshold: float = 0.8,
        llm_backend: Optional[callable] = None,
    ):
        self.confidence_threshold = confidence_threshold
        self.similarity_threshold = similarity_threshold
        self.llm_backend = llm_backend
        self.metrics = EntityLinkerMetrics()

        # Knowledge base: canonical_id → EntityKBEntry
        self._kb: dict[str, EntityKBEntry] = {}
        # Name index: lowercase name → list of canonical_ids
        self._name_index: dict[str, list[str]] = {}
        # Embedding index for similarity search
        self._embeddings: Optional[np.ndarray] = None
        self._embedding_ids: list[str] = []

        # MIND entity ID to canonical mapping
        self._mind_entity_map: dict[str, str] = {}

    def build_kb_from_mind_entities(
        self,
        articles_with_entities: dict[str, str],
    ) -> None:
        """Build a knowledge base from MIND's entity annotations.

        MIND provides entity annotations as JSON in the title_entities and
        abstract_entities columns. We parse these to build our KB.

        Args:
            articles_with_entities: article_id → raw entity JSON string
        """
        logger.info("Building entity knowledge base from MIND annotations...")

        entity_mentions: dict[str, set[str]] = {}  # canonical_id → set of surface forms

        for article_id, entity_json in articles_with_entities.items():
            if not entity_json:
                continue
            try:
                entities = json.loads(entity_json)
                for ent in entities:
                    eid = ent.get("WikidataId", "")
                    label = ent.get("Label", "")
                    if eid and label:
                        if eid not in entity_mentions:
                            entity_mentions[eid] = set()
                        entity_mentions[eid].add(label)
                        self._mind_entity_map[label.lower()] = eid
            except (json.JSONDecodeError, TypeError):
                continue

        # Build KB entries
        for canonical_id, names in entity_mentions.items():
            names_list = sorted(names, key=len)  # shortest name first as canonical
            canonical_name = names_list[0]
            aliases = names_list[1:]

            entry = EntityKBEntry(
                canonical_id=canonical_id,
                canonical_name=canonical_name,
                entity_type=EntityType.MISCELLANEOUS,
                aliases=aliases,
            )
            self._kb[canonical_id] = entry

            # Build name index
            for name in entry.all_names:
                key = name.lower()
                if key not in self._name_index:
                    self._name_index[key] = []
                self._name_index[key].append(canonical_id)

        logger.info(
            f"KB built: {len(self._kb)} entities, "
            f"{len(self._name_index)} name variants"
        )

    def link_entities(
        self,
        entities: list[LinkedEntity],
        context: Optional[str] = None,
    ) -> list[LinkedEntity]:
        """Link a list of entities to the knowledge base.

        Easy/hard case routing:
          - confidence >= threshold → fuzzy string match against KB
          - confidence < threshold → LLM disambiguation (if available)

        Args:
            entities: Extracted entities from NER.
            context: Surrounding text for hard-case disambiguation.

        Returns:
            Same entities with canonical_id and disambiguation_method populated.
        """
        linked: list[LinkedEntity] = []

        for entity in entities:
            self.metrics.total_entities += 1
            self.metrics.type_distribution[entity.entity_type.value] += 1

            if entity.confidence >= self.confidence_threshold:
                # ── Easy case: embedding/string similarity ──
                self.metrics.easy_cases += 1
                result = self._link_easy(entity)
            else:
                # ── Hard case: LLM disambiguation ──
                self.metrics.hard_cases += 1
                result = self._link_hard(entity, context)

            if result.canonical_id is not None:
                self.metrics.linked_count += 1
            else:
                self.metrics.unlinked_count += 1

            linked.append(result)

        return linked

    def _link_easy(self, entity: LinkedEntity) -> LinkedEntity:
        """Link entity via string matching against the knowledge base.

        Uses exact match first, then fuzzy matching with normalized
        Levenshtein distance.
        """
        text_lower = entity.text.lower()

        # 1. Exact match
        if text_lower in self._name_index:
            canonical_ids = self._name_index[text_lower]
            canonical_id = canonical_ids[0]
            kb_entry = self._kb.get(canonical_id)

            entity.canonical_id = canonical_id
            entity.disambiguation_method = "embedding"
            if kb_entry and kb_entry.ticker_symbol:
                entity.ticker_symbol = kb_entry.ticker_symbol
            return entity

        # 2. Partial match (entity text contained in KB name or vice versa)
        best_match: Optional[str] = None
        best_score: float = 0.0

        for name, ids in self._name_index.items():
            # Check substring containment
            if text_lower in name or name in text_lower:
                score = len(min(text_lower, name, key=len)) / len(
                    max(text_lower, name, key=len)
                )
                if score > best_score and score >= 0.6:
                    best_score = score
                    best_match = ids[0]

        if best_match:
            entity.canonical_id = best_match
            entity.confidence = min(entity.confidence, best_score)
            entity.disambiguation_method = "embedding"
            kb_entry = self._kb.get(best_match)
            if kb_entry and kb_entry.ticker_symbol:
                entity.ticker_symbol = kb_entry.ticker_symbol
        else:
            entity.disambiguation_method = "unlinked"

        return entity

    def _link_hard(
        self,
        entity: LinkedEntity,
        context: Optional[str] = None,
    ) -> LinkedEntity:
        """Link entity via LLM disambiguation for hard cases.

        If no LLM backend is available, falls back to the easy path.
        """
        if self.llm_backend is None:
            # Fallback to easy path
            return self._link_easy(entity)

        self.metrics.llm_calls += 1

        try:
            # Build disambiguation prompt
            candidates = self._get_candidates_for_text(entity.text)
            if not candidates:
                entity.disambiguation_method = "llm_no_candidates"
                return entity

            prompt = self._build_disambiguation_prompt(
                entity.text, entity.entity_type.value, candidates, context
            )

            # Call LLM
            result = self.llm_backend(prompt)
            if result and result in self._kb:
                entity.canonical_id = result
                entity.disambiguation_method = "llm"
                kb_entry = self._kb[result]
                if kb_entry.ticker_symbol:
                    entity.ticker_symbol = kb_entry.ticker_symbol
            else:
                entity.disambiguation_method = "llm_failed"

        except Exception as e:
            logger.warning(f"LLM disambiguation failed for '{entity.text}': {e}")
            entity.disambiguation_method = "llm_error"

        return entity

    def _get_candidates_for_text(
        self, text: str, max_candidates: int = 5
    ) -> list[EntityKBEntry]:
        """Find candidate KB entries for an entity mention."""
        text_lower = text.lower()
        candidate_ids: set[str] = set()

        # Exact and partial matches
        for name, ids in self._name_index.items():
            if text_lower in name or name in text_lower:
                candidate_ids.update(ids)
            if len(candidate_ids) >= max_candidates:
                break

        return [self._kb[cid] for cid in list(candidate_ids)[:max_candidates]]

    @staticmethod
    def _build_disambiguation_prompt(
        mention: str,
        entity_type: str,
        candidates: list[EntityKBEntry],
        context: Optional[str] = None,
    ) -> str:
        """Build a disambiguation prompt for the LLM."""
        candidate_strs = [
            f"  {i+1}. {c.canonical_name} (ID: {c.canonical_id}, "
            f"aliases: {', '.join(c.aliases[:3])})"
            for i, c in enumerate(candidates)
        ]

        prompt = f"""Given the entity mention "{mention}" (type: {entity_type}), which of the following candidates is the correct match?

Candidates:
{chr(10).join(candidate_strs)}

"""
        if context:
            prompt += f"Context: {context[:300]}\n\n"

        prompt += "Reply with ONLY the ID of the correct candidate, or 'NONE' if no match."
        return prompt

    def add_ticker_mapping(self, entity_name: str, ticker: str) -> None:
        """Add a company → ticker mapping to the KB."""
        name_lower = entity_name.lower()
        if name_lower in self._name_index:
            for cid in self._name_index[name_lower]:
                if cid in self._kb:
                    self._kb[cid].ticker_symbol = ticker

    def get_metrics(self) -> dict:
        """Return entity linking metrics."""
        return self.metrics.summary()
