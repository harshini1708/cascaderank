"""
Named Entity Recognition module.

Extracts person, organization, location, and miscellaneous entities from
article text using a BERT-based NER model (dslim/bert-base-NER).

Supports batch processing and provides structured entity outputs with
confidence scores for downstream entity linking.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from data.schema import EntityType, LinkedEntity

logger = logging.getLogger(__name__)


class NERExtractor:
    """Extract named entities from text using a transformer-based NER model.

    Uses the dslim/bert-base-NER model by default, which provides
    PER/ORG/LOC/MISC entity labels with confidence scores.
    """

    # Map NER model labels to our EntityType enum
    LABEL_MAP = {
        "B-PER": EntityType.PERSON,
        "I-PER": EntityType.PERSON,
        "B-ORG": EntityType.ORGANIZATION,
        "I-ORG": EntityType.ORGANIZATION,
        "B-LOC": EntityType.LOCATION,
        "I-LOC": EntityType.LOCATION,
        "B-MISC": EntityType.MISCELLANEOUS,
        "I-MISC": EntityType.MISCELLANEOUS,
    }

    def __init__(
        self,
        model_name: str = "dslim/bert-base-NER",
        confidence_threshold: float = 0.7,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.device = device
        self._pipeline = None
        self._load_time_ms: float = 0

    def _ensure_loaded(self) -> None:
        """Lazy-load the NER pipeline."""
        if self._pipeline is not None:
            return

        logger.info(f"Loading NER model: {self.model_name}")
        start = time.perf_counter()

        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForTokenClassification.from_pretrained(self.model_name)

        self._pipeline = pipeline(
            "ner",
            model=model,
            tokenizer=tokenizer,
            device=self.device if self.device != "cpu" else -1,
            aggregation_strategy="simple",
        )

        self._load_time_ms = (time.perf_counter() - start) * 1000
        logger.info(f"NER model loaded in {self._load_time_ms:.0f}ms")

    def extract(self, text: str) -> list[LinkedEntity]:
        """Extract entities from a single text.

        Args:
            text: Input text to extract entities from.

        Returns:
            List of LinkedEntity objects with basic extraction info.
            The canonical_id field is left as None — entity linking
            is handled by EntityLinker.
        """
        self._ensure_loaded()
        assert self._pipeline is not None

        if not text or not text.strip():
            return []

        start = time.perf_counter()

        # Truncate very long texts to avoid OOM
        max_len = 512
        if len(text.split()) > max_len:
            text = " ".join(text.split()[:max_len])

        raw_entities = self._pipeline(text)
        latency_ms = (time.perf_counter() - start) * 1000

        # Process and filter entities
        entities: list[LinkedEntity] = []
        seen_texts: set[str] = set()

        for ent in raw_entities:
            # Map entity group to our type
            entity_group = ent.get("entity_group", "")
            entity_type = self._map_entity_type(entity_group)
            if entity_type is None:
                continue

            # Filter by confidence
            confidence = float(ent.get("score", 0))
            if confidence < self.confidence_threshold:
                continue

            # Clean and deduplicate entity text
            entity_text = ent.get("word", "").strip()
            if not entity_text or entity_text.lower() in seen_texts:
                continue
            seen_texts.add(entity_text.lower())

            entities.append(
                LinkedEntity(
                    text=entity_text,
                    entity_type=entity_type,
                    canonical_id=None,  # Set by EntityLinker
                    confidence=confidence,
                    ticker_symbol=None,
                    disambiguation_method="pending",
                )
            )

        logger.debug(
            f"NER extracted {len(entities)} entities in {latency_ms:.1f}ms "
            f"(from {len(raw_entities)} raw)"
        )
        return entities

    def extract_batch(
        self, texts: list[str], batch_size: int = 32
    ) -> list[list[LinkedEntity]]:
        """Extract entities from multiple texts in batches.

        Args:
            texts: List of input texts.
            batch_size: Processing batch size.

        Returns:
            List of entity lists, one per input text.
        """
        self._ensure_loaded()

        results: list[list[LinkedEntity]] = []
        start = time.perf_counter()

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_results = [self.extract(text) for text in batch]
            results.extend(batch_results)

        total_entities = sum(len(r) for r in results)
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            f"Batch NER: {len(texts)} texts → {total_entities} entities "
            f"in {latency_ms:.0f}ms"
        )
        return results

    def extract_from_article_parts(
        self,
        title: str,
        abstract: Optional[str] = None,
    ) -> list[LinkedEntity]:
        """Extract entities from both title and abstract, deduplicating.

        Entities found in the title get a slight confidence boost since
        headline entities are usually more important.
        """
        title_entities = self.extract(title)
        # Boost title entity confidence
        for ent in title_entities:
            ent.confidence = min(1.0, ent.confidence * 1.1)

        abstract_entities = []
        if abstract:
            abstract_entities = self.extract(abstract)

        # Merge, preferring title entities for duplicates
        seen = {e.text.lower() for e in title_entities}
        merged = list(title_entities)
        for ent in abstract_entities:
            if ent.text.lower() not in seen:
                merged.append(ent)
                seen.add(ent.text.lower())

        return merged

    @staticmethod
    def _map_entity_type(entity_group: str) -> Optional[EntityType]:
        """Map an NER model label to our EntityType enum."""
        mapping = {
            "PER": EntityType.PERSON,
            "ORG": EntityType.ORGANIZATION,
            "LOC": EntityType.LOCATION,
            "MISC": EntityType.MISCELLANEOUS,
        }
        return mapping.get(entity_group)

    @property
    def stats(self) -> dict:
        """Return model stats."""
        return {
            "model_name": self.model_name,
            "confidence_threshold": self.confidence_threshold,
            "device": self.device,
            "load_time_ms": self._load_time_ms,
            "is_loaded": self._pipeline is not None,
        }
