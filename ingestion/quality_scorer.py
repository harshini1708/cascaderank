"""
Content quality scoring.

Computes a calibrated quality score (0–1) for each article by combining
multiple quality signals in a weighted linear ensemble. Inspired by
recent research on data filtering networks for content quality assessment.

Signals:
  1. Article length (proxy for depth)
  2. Entity density (entities per 100 words — higher = more informative)
  3. Source reputation (publisher → tier mapping from model_registry.yaml)
  4. Abstract presence (boolean signal)
  5. Readability score (Flesch-Kincaid via textstat)
  6. LLM-assessed quality (from enricher, if available)

All weights are configurable via QualityConfig.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from data.schema import Article, LinkedEntity, LLMEnrichment, QualityScore

logger = logging.getLogger(__name__)

# Default source reputation tiers (can be overridden from model_registry.yaml)
DEFAULT_SOURCE_TIERS: dict[str, int] = {}

TIER_SCORES = {
    1: 1.0,   # Premium publishers
    2: 0.7,   # Established publishers
    3: 0.5,   # Other known publishers
}
DEFAULT_TIER_SCORE = 0.3  # Unknown publishers


@dataclass
class QualityWeights:
    """Configurable weights for quality signal combination.

    All weights should sum to ~1.0 for interpretability, but the
    final score is min-max clipped to [0, 1] regardless.
    """

    weight_length: float = 0.15
    weight_entity_density: float = 0.15
    weight_source_reputation: float = 0.20
    weight_has_abstract: float = 0.10
    weight_readability: float = 0.15
    weight_llm_quality: float = 0.25

    # Length normalization parameters
    ideal_length_words: int = 500
    max_length_words: int = 2000

    @property
    def total_weight(self) -> float:
        return (
            self.weight_length
            + self.weight_entity_density
            + self.weight_source_reputation
            + self.weight_has_abstract
            + self.weight_readability
            + self.weight_llm_quality
        )


class QualityScorer:
    """Compute article content quality scores.

    Uses a weighted linear combination of quality signals, each
    normalized to [0, 1]. The final score is interpretable as a
    ranking feature.

    Args:
        weights: Quality signal weights configuration.
        source_tiers: Publisher name → tier number (1=premium, 2=established, 3=known).
    """

    def __init__(
        self,
        weights: Optional[QualityWeights] = None,
        source_tiers: Optional[dict[str, int]] = None,
    ):
        self.weights = weights or QualityWeights()
        self.source_tiers = source_tiers or {}
        self._total_scored: int = 0
        self._score_sum: float = 0.0

    def load_source_tiers_from_registry(self, registry_path: str) -> None:
        """Load source reputation tiers from model_registry.yaml.

        Args:
            registry_path: Path to the YAML registry file.
        """
        try:
            import yaml

            with open(registry_path, "r") as f:
                registry = yaml.safe_load(f)

            tiers = registry.get("source_tiers", {})
            for tier_name, publishers in tiers.items():
                tier_num = int(tier_name.split("_")[1])
                for pub in publishers:
                    self.source_tiers[pub.lower()] = tier_num

            logger.info(
                f"Loaded {len(self.source_tiers)} publisher reputation entries"
            )
        except Exception as e:
            logger.warning(f"Could not load source tiers: {e}")

    def score(
        self,
        article: Article,
        entities: Optional[list[LinkedEntity]] = None,
        llm_enrichment: Optional[LLMEnrichment] = None,
    ) -> QualityScore:
        """Compute quality score for an article.

        Args:
            article: The article to score.
            entities: Extracted entities (for density calculation).
            llm_enrichment: LLM enrichment results (for LLM quality signal).

        Returns:
            QualityScore with overall score, per-feature contributions,
            and raw feature values.
        """
        start = time.perf_counter()

        # ── Compute raw feature values ──
        raw_features: dict[str, float] = {}

        # 1. Article length score
        word_count = len(article.full_text.split())
        raw_features["word_count"] = float(word_count)
        length_score = self._score_length(word_count)
        raw_features["length_score"] = length_score

        # 2. Entity density (entities per 100 words)
        entity_count = len(entities) if entities else 0
        entity_density = (entity_count / max(word_count, 1)) * 100
        raw_features["entity_count"] = float(entity_count)
        raw_features["entity_density"] = entity_density
        density_score = min(entity_density / 5.0, 1.0)  # Cap at 5 entities/100 words
        raw_features["density_score"] = density_score

        # 3. Source reputation
        reputation_score = self._score_source_reputation(article.publisher)
        raw_features["reputation_score"] = reputation_score
        raw_features["publisher"] = 0.0  # Placeholder for logging

        # 4. Has abstract
        has_abstract = (
            article.abstract is not None
            and len(article.abstract.strip()) > 0
        )
        abstract_score = 1.0 if has_abstract else 0.0
        raw_features["has_abstract"] = abstract_score

        # 5. Readability score (Flesch-Kincaid)
        readability_score = self._score_readability(article.full_text)
        raw_features["readability_score"] = readability_score

        # 6. LLM-assessed quality
        llm_quality = 0.5  # Default neutral score if no LLM enrichment
        if llm_enrichment is not None:
            llm_quality = llm_enrichment.llm_quality_score
        raw_features["llm_quality"] = llm_quality

        # ── Weighted combination ──
        feature_contributions: dict[str, float] = {}

        contributions = [
            ("length", length_score, self.weights.weight_length),
            ("entity_density", density_score, self.weights.weight_entity_density),
            ("source_reputation", reputation_score, self.weights.weight_source_reputation),
            ("has_abstract", abstract_score, self.weights.weight_has_abstract),
            ("readability", readability_score, self.weights.weight_readability),
            ("llm_quality", llm_quality, self.weights.weight_llm_quality),
        ]

        overall_score = 0.0
        for name, value, weight in contributions:
            contribution = value * weight
            feature_contributions[name] = round(contribution, 4)
            overall_score += contribution

        # Normalize by total weight (in case weights don't sum to 1.0)
        total_weight = self.weights.total_weight
        if total_weight > 0:
            overall_score /= total_weight

        # Clip to [0, 1]
        overall_score = max(0.0, min(1.0, overall_score))

        latency_ms = (time.perf_counter() - start) * 1000
        self._total_scored += 1
        self._score_sum += overall_score

        logger.debug(
            f"Quality score for {article.article_id}: {overall_score:.3f} "
            f"(top signal: {max(feature_contributions, key=feature_contributions.get)}) "
            f"in {latency_ms:.1f}ms"
        )

        return QualityScore(
            article_id=article.article_id,
            overall_score=round(overall_score, 4),
            feature_contributions=feature_contributions,
            raw_features={k: round(v, 4) for k, v in raw_features.items()},
        )

    def score_batch(
        self,
        articles: list[Article],
        entities_map: Optional[dict[str, list[LinkedEntity]]] = None,
        llm_map: Optional[dict[str, LLMEnrichment]] = None,
    ) -> list[QualityScore]:
        """Score multiple articles.

        Args:
            articles: List of articles.
            entities_map: article_id → entities.
            llm_map: article_id → LLM enrichment results.

        Returns:
            List of QualityScore objects (same order as input articles).
        """
        start = time.perf_counter()
        results: list[QualityScore] = []

        for article in articles:
            entities = (
                entities_map.get(article.article_id) if entities_map else None
            )
            llm = llm_map.get(article.article_id) if llm_map else None
            results.append(self.score(article, entities=entities, llm_enrichment=llm))

        total_ms = (time.perf_counter() - start) * 1000
        avg_score = sum(r.overall_score for r in results) / len(results) if results else 0
        logger.info(
            f"Batch scored {len(articles)} articles in {total_ms:.0f}ms "
            f"(avg quality: {avg_score:.3f})"
        )

        return results

    def _score_length(self, word_count: int) -> float:
        """Score article length with diminishing returns.

        Peak score at ideal_length_words, gradual decline after max_length_words.
        Very short articles (<50 words) get low scores.
        """
        ideal = self.weights.ideal_length_words
        max_len = self.weights.max_length_words

        if word_count < 20:
            return 0.1
        elif word_count < 50:
            return 0.3
        elif word_count <= ideal:
            # Linear ramp up to ideal length
            return 0.5 + 0.5 * (word_count / ideal)
        elif word_count <= max_len:
            # Slight decline after ideal but still good
            return 1.0 - 0.2 * ((word_count - ideal) / (max_len - ideal))
        else:
            # Beyond max — slight penalty for being too long
            return 0.7

    def _score_source_reputation(self, publisher: Optional[str]) -> float:
        """Score publisher reputation based on tier mapping."""
        if not publisher:
            return DEFAULT_TIER_SCORE

        publisher_lower = publisher.lower()

        # Direct match
        if publisher_lower in self.source_tiers:
            tier = self.source_tiers[publisher_lower]
            return TIER_SCORES.get(tier, DEFAULT_TIER_SCORE)

        # Partial match (publisher domain might not exactly match registry)
        for name, tier in self.source_tiers.items():
            if name in publisher_lower or publisher_lower in name:
                return TIER_SCORES.get(tier, DEFAULT_TIER_SCORE)

        return DEFAULT_TIER_SCORE

    def _score_readability(self, text: str) -> float:
        """Score readability using Flesch-Kincaid.

        Maps the Flesch Reading Ease score (0–100) to a 0–1 quality
        signal. Mid-range readability (60–80) is considered ideal for
        news content — too simple is thin, too complex is academic.
        """
        if not text or len(text.split()) < 10:
            return 0.5  # Not enough text to assess

        try:
            import textstat

            fre = textstat.flesch_reading_ease(text)
            # FRE ranges: 0 (very hard) to 100 (very easy)
            # News articles should be in the 50-80 range
            if 50 <= fre <= 80:
                return 1.0  # Ideal range
            elif 30 <= fre < 50:
                return 0.7  # Academic but acceptable
            elif 80 < fre <= 100:
                return 0.7  # Easy but acceptable
            elif fre < 30:
                return 0.4  # Too academic
            else:
                return 0.5  # Fallback
        except Exception:
            return 0.5  # Fallback if textstat fails

    def feature_importance(self) -> dict[str, float]:
        """Return feature importance (weight contribution per signal).

        Shows which quality signals have the most influence on the
        final score — useful for explainability.
        """
        total = self.weights.total_weight
        if total == 0:
            return {}

        return {
            "length": round(self.weights.weight_length / total, 3),
            "entity_density": round(self.weights.weight_entity_density / total, 3),
            "source_reputation": round(self.weights.weight_source_reputation / total, 3),
            "has_abstract": round(self.weights.weight_has_abstract / total, 3),
            "readability": round(self.weights.weight_readability / total, 3),
            "llm_quality": round(self.weights.weight_llm_quality / total, 3),
        }

    @property
    def stats(self) -> dict:
        """Return scorer statistics."""
        return {
            "total_scored": self._total_scored,
            "avg_score": (
                round(self._score_sum / self._total_scored, 3)
                if self._total_scored > 0
                else 0
            ),
            "feature_importance": self.feature_importance(),
            "num_source_tiers": len(self.source_tiers),
        }
