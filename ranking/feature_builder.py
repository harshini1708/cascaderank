"""
Feature Builder — constructs ranking features per (user, article) pair.

Builds the feature matrix used by the lightweight ranker (Stage 2).
Features capture user-article relevance, article quality, freshness,
source information, and contextual signals.

Features per (user, article) pair:
  - Embedding cosine similarity (user vec ↔ article vec)
  - Topic overlap score
  - Entity overlap
  - Article quality score
  - Article freshness (hours since publish, with decay)
  - Source tier (premium publisher vs. unknown)
  - Candidate source (ann/popularity/editorial — one-hot)
  - Category match (user's top categories vs. article category)
  - Time-of-day relevance
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Optional

import numpy as np

from data.schema import (
    Candidate,
    CandidateSource,
    EnrichedArticle,
    UserProfile,
)

logger = logging.getLogger(__name__)

# Feature names for documentation and importance logging
FEATURE_NAMES = [
    "cosine_similarity",
    "topic_overlap",
    "entity_overlap",
    "quality_score",
    "freshness_hours",
    "freshness_decay",
    "source_tier",
    "has_abstract",
    "word_count_norm",
    "entity_count",
    "source_ann",
    "source_popularity",
    "source_editorial",
    "category_match",
    "top_category_score",
    "hour_of_day_norm",
    "interaction_count_norm",
]


class FeatureBuilder:
    """Build ranking features for (user, candidate) pairs.

    Computes a fixed-size feature vector for each candidate article
    given a user profile. Features are designed to capture multiple
    dimensions of relevance.

    Args:
        source_tiers: Publisher name → tier number mapping.
        freshness_lambda: Time-decay rate for freshness.
    """

    def __init__(
        self,
        source_tiers: Optional[dict[str, int]] = None,
        freshness_lambda: float = 0.05,
    ):
        self.source_tiers = source_tiers or {}
        self.freshness_lambda = freshness_lambda

    def build_features(
        self,
        user_profile: UserProfile,
        candidate: Candidate,
        enriched_article: Optional[EnrichedArticle] = None,
        article_embedding: Optional[np.ndarray] = None,
        user_embedding: Optional[np.ndarray] = None,
        reference_time: Optional[float] = None,
        hour_of_day: Optional[int] = None,
    ) -> dict[str, float]:
        """Build feature dict for a single (user, candidate) pair.

        Args:
            user_profile: User profile with interaction history.
            candidate: Candidate article from retrieval.
            enriched_article: Full enriched article (if available).
            article_embedding: Article embedding vector.
            user_embedding: User embedding vector.
            reference_time: Current time for freshness calculation.
            hour_of_day: Current hour (0-23) for contextual features.

        Returns:
            Feature name → value dictionary.
        """
        features: dict[str, float] = {}
        ref_time = reference_time or time.time()

        # ── 1. Cosine similarity ──
        if user_embedding is not None and article_embedding is not None:
            sim = float(np.dot(user_embedding, article_embedding))
            features["cosine_similarity"] = max(-1.0, min(1.0, sim))
        else:
            features["cosine_similarity"] = 0.0

        # ── 2. Topic overlap ──
        features["topic_overlap"] = self._compute_topic_overlap(
            user_profile, enriched_article
        )

        # ── 3. Entity overlap ──
        features["entity_overlap"] = self._compute_entity_overlap(
            user_profile, enriched_article
        )

        # ── 4. Quality score ──
        if enriched_article and enriched_article.quality_score:
            features["quality_score"] = enriched_article.quality_score.overall_score
        else:
            features["quality_score"] = 0.5  # Default

        # ── 5. Freshness ──
        if enriched_article and enriched_article.article.publish_time:
            hours = (
                ref_time
                - enriched_article.article.publish_time.timestamp()
            ) / 3600.0
        else:
            hours = 24.0  # Default: 1 day
        features["freshness_hours"] = min(hours, 168.0)  # Cap at 1 week
        features["freshness_decay"] = math.exp(
            -self.freshness_lambda * features["freshness_hours"]
        )

        # ── 6. Source tier ──
        publisher = (
            enriched_article.article.publisher
            if enriched_article
            else None
        )
        features["source_tier"] = self._get_source_tier_score(publisher)

        # ── 7. Article features ──
        if enriched_article:
            features["has_abstract"] = (
                1.0 if enriched_article.article.abstract else 0.0
            )
            features["word_count_norm"] = min(
                len(enriched_article.article.full_text.split()) / 500.0, 2.0
            )
            features["entity_count"] = min(
                len(enriched_article.entities) / 10.0, 1.0
            )
        else:
            features["has_abstract"] = 0.0
            features["word_count_norm"] = 0.0
            features["entity_count"] = 0.0

        # ── 8. Candidate source (one-hot) ──
        features["source_ann"] = 1.0 if candidate.source == CandidateSource.ANN else 0.0
        features["source_popularity"] = (
            1.0 if candidate.source == CandidateSource.POPULARITY else 0.0
        )
        features["source_editorial"] = (
            1.0 if candidate.source == CandidateSource.EDITORIAL else 0.0
        )

        # ── 9. Category match ──
        if enriched_article:
            category = enriched_article.article.category.lower()
            cat_engagement = user_profile.category_engagement.get(category, 0.0)
            features["category_match"] = min(cat_engagement, 1.0)

            # Score from user's top category
            if user_profile.category_engagement:
                top_cat_score = max(user_profile.category_engagement.values())
                features["top_category_score"] = (
                    cat_engagement / max(top_cat_score, 0.01)
                )
            else:
                features["top_category_score"] = 0.0
        else:
            features["category_match"] = 0.0
            features["top_category_score"] = 0.0

        # ── 10. Contextual: time of day ──
        hour = hour_of_day if hour_of_day is not None else 12
        features["hour_of_day_norm"] = hour / 23.0

        # ── 11. User engagement level ──
        features["interaction_count_norm"] = min(
            user_profile.interaction_count / 100.0, 1.0
        )

        return features

    def build_features_batch(
        self,
        user_profile: UserProfile,
        candidates: list[Candidate],
        enriched_map: Optional[dict[str, EnrichedArticle]] = None,
        embeddings_map: Optional[dict[str, np.ndarray]] = None,
        user_embedding: Optional[np.ndarray] = None,
        reference_time: Optional[float] = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Build feature matrix for a batch of candidates.

        Args:
            user_profile: User profile.
            candidates: List of candidate articles.
            enriched_map: article_id → EnrichedArticle.
            embeddings_map: article_id → embedding vector.
            user_embedding: User embedding.
            reference_time: Current time.

        Returns:
            Tuple of (feature_matrix [n_candidates x n_features], feature_names).
        """
        start = time.perf_counter()

        feature_dicts = []
        for candidate in candidates:
            enriched = (
                enriched_map.get(candidate.article_id)
                if enriched_map
                else None
            )
            art_emb = (
                embeddings_map.get(candidate.article_id)
                if embeddings_map
                else None
            )

            features = self.build_features(
                user_profile=user_profile,
                candidate=candidate,
                enriched_article=enriched,
                article_embedding=art_emb,
                user_embedding=user_embedding,
                reference_time=reference_time,
            )
            feature_dicts.append(features)

        # Convert to matrix
        feature_names = sorted(feature_dicts[0].keys()) if feature_dicts else FEATURE_NAMES
        matrix = np.zeros(
            (len(feature_dicts), len(feature_names)), dtype=np.float32
        )
        for i, fd in enumerate(feature_dicts):
            for j, name in enumerate(feature_names):
                matrix[i, j] = fd.get(name, 0.0)

        latency_ms = (time.perf_counter() - start) * 1000
        logger.debug(
            f"Built features for {len(candidates)} candidates "
            f"({len(feature_names)} features) in {latency_ms:.1f}ms"
        )

        return matrix, feature_names

    def _compute_topic_overlap(
        self,
        user: UserProfile,
        article: Optional[EnrichedArticle],
    ) -> float:
        """Compute Jaccard-like topic overlap between user and article."""
        if not article or not article.topic_scores:
            return 0.0

        article_topics = set(article.topic_scores.active_topics)
        if not article_topics:
            return 0.0

        # User's engaged categories as topic proxy
        user_topics = set(
            cat for cat, eng in user.category_engagement.items() if eng > 0.1
        )

        if not user_topics:
            return 0.0

        overlap = len(article_topics & user_topics)
        union = len(article_topics | user_topics)
        return overlap / max(union, 1)

    def _compute_entity_overlap(
        self,
        user: UserProfile,
        article: Optional[EnrichedArticle],
    ) -> float:
        """Compute entity affinity overlap."""
        if not article or not article.entities:
            return 0.0

        if not user.entity_affinity:
            return 0.0

        total_affinity = 0.0
        for entity in article.entities:
            # Check by canonical_id
            if entity.canonical_id and entity.canonical_id in user.entity_affinity:
                total_affinity += user.entity_affinity[entity.canonical_id]
            # Check by text
            elif entity.text.lower() in {k.lower() for k in user.entity_affinity}:
                total_affinity += 0.5  # Partial match

        # Normalize
        return min(total_affinity / max(len(article.entities), 1), 1.0)

    def _get_source_tier_score(self, publisher: Optional[str]) -> float:
        """Score publisher reputation."""
        if not publisher:
            return 0.3

        publisher_lower = publisher.lower()
        tier = self.source_tiers.get(publisher_lower, 4)

        tier_scores = {1: 1.0, 2: 0.7, 3: 0.5, 4: 0.3}
        return tier_scores.get(tier, 0.3)

    @property
    def feature_names(self) -> list[str]:
        return FEATURE_NAMES

    @property
    def num_features(self) -> int:
        return len(FEATURE_NAMES)
