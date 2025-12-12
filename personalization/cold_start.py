"""
Cold-Start Handler — BayesCNS-inspired approach.

New users have no interaction history, so personalized recommendations
are impossible. This module blends population-level priors with the
user's emerging signal as they interact.

Inspired by:
  - BayesCNS (Bayesian Cold-start News Recommendation with Side info)
  - Thompson sampling for exploration
  - The common industry approach of defaulting to editorial content for new users

Strategy:
  Prior: population-level topic distribution + editorial picks
  Posterior: blend prior with user's emerging category/entity signal
  blend_weight = 1 / (1 + β * interaction_count)

  At 0 interactions: 100% prior
  At 10 interactions: ~50% prior
  At 50 interactions: ~10% prior
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

from data.schema import Candidate, CandidateSource, ScoredCandidate, UserProfile

logger = logging.getLogger(__name__)


class ColdStartHandler:
    """Bayesian cold-start recommendation blending.

    Smoothly transitions from population priors to personalized
    recommendations as user interactions accumulate.

    Args:
        blend_beta: Controls blending speed (higher = faster transition).
        min_interactions_for_personalization: Below this, use full prior.
        exploration_rate: Thompson sampling exploration (epsilon-greedy fallback).
        population_embedding: Population-average embedding vector.
        population_topic_dist: Topic → average engagement across all users.
    """

    def __init__(
        self,
        blend_beta: float = 0.2,
        min_interactions_for_personalization: int = 3,
        exploration_rate: float = 0.1,
        population_embedding: Optional[np.ndarray] = None,
        population_topic_dist: Optional[dict[str, float]] = None,
    ):
        self.blend_beta = blend_beta
        self.min_interactions = min_interactions_for_personalization
        self.exploration_rate = exploration_rate
        self.population_embedding = population_embedding
        self.population_topic_dist = population_topic_dist or {}

    def compute_blend_weight(self, interaction_count: int) -> float:
        """Compute prior blend weight based on interaction count.

        Returns value in [0, 1] where 1 = full prior, 0 = full personal.

        Uses sigmoid-like decay:
          w = 1 / (1 + β * count)
        """
        if interaction_count < self.min_interactions:
            return 1.0

        return 1.0 / (1.0 + self.blend_beta * interaction_count)

    def blend_embedding(
        self,
        user_embedding: Optional[np.ndarray],
        interaction_count: int,
    ) -> np.ndarray:
        """Blend user embedding with population prior.

        For cold-start users, returns (mostly) the population embedding.
        As interactions grow, transitions to the user's personal embedding.

        Args:
            user_embedding: User's current embedding (may be None for new users).
            interaction_count: Number of interactions so far.

        Returns:
            Blended embedding vector.
        """
        prior_weight = self.compute_blend_weight(interaction_count)

        # Population prior
        if self.population_embedding is None:
            pop_emb = np.zeros(384, dtype=np.float32)
        else:
            pop_emb = self.population_embedding

        # User signal
        if user_embedding is None:
            user_emb = np.zeros_like(pop_emb)
        else:
            user_emb = user_embedding

        # Blend
        blended = prior_weight * pop_emb + (1 - prior_weight) * user_emb

        # Normalize
        norm = np.linalg.norm(blended)
        if norm > 0:
            blended /= norm

        logger.debug(
            f"Cold-start blend: prior_weight={prior_weight:.2f}, "
            f"interactions={interaction_count}"
        )
        return blended.astype(np.float32)

    def blend_category_engagement(
        self,
        user_engagement: dict[str, float],
        interaction_count: int,
    ) -> dict[str, float]:
        """Blend user's category engagement with population distribution.

        For cold-start users, uses the population topic distribution
        (which categories are globally popular) as a prior.

        Returns:
            Blended category → engagement mapping.
        """
        prior_weight = self.compute_blend_weight(interaction_count)

        blended: dict[str, float] = {}

        # Get all categories from both sources
        all_categories = set(user_engagement.keys()) | set(
            self.population_topic_dist.keys()
        )

        for cat in all_categories:
            user_score = user_engagement.get(cat, 0.0)
            pop_score = self.population_topic_dist.get(cat, 0.0)
            blended[cat] = prior_weight * pop_score + (1 - prior_weight) * user_score

        return blended

    def should_explore(self, interaction_count: int) -> bool:
        """Decide whether to explore (show non-personalized content).

        Uses epsilon-greedy with decaying exploration rate.
        More exploration for cold-start users.

        Args:
            interaction_count: User's interaction count.

        Returns:
            True if we should explore (show diverse/editorial content).
        """
        # Higher exploration for cold-start users
        effective_epsilon = self.exploration_rate * (
            1.0 + 2.0 / (1.0 + interaction_count)
        )
        effective_epsilon = min(effective_epsilon, 0.5)  # Cap at 50%

        return np.random.random() < effective_epsilon

    def get_cold_start_candidates(
        self,
        editorial_candidates: list[Candidate],
        popular_candidates: list[Candidate],
        k: int = 10,
    ) -> list[Candidate]:
        """Get recommendation candidates for a cold-start user.

        Strategy: mix editorial picks + popular articles.
        Editorial picks get priority (standard practice for new users).

        Args:
            editorial_candidates: Human-curated top stories.
            popular_candidates: Trending articles.
            k: Number of candidates.

        Returns:
            Blended candidate list.
        """
        result: list[Candidate] = []
        seen_ids: set[str] = set()

        # 60% editorial, 40% popular
        editorial_k = int(k * 0.6)
        popular_k = k - editorial_k

        for c in editorial_candidates[:editorial_k]:
            if c.article_id not in seen_ids:
                result.append(c)
                seen_ids.add(c.article_id)

        for c in popular_candidates[:popular_k]:
            if c.article_id not in seen_ids:
                result.append(c)
                seen_ids.add(c.article_id)

        # Fill remaining
        for c in popular_candidates:
            if len(result) >= k:
                break
            if c.article_id not in seen_ids:
                result.append(c)
                seen_ids.add(c.article_id)

        return result[:k]

    def compute_population_prior(
        self,
        all_embeddings: list[np.ndarray],
        topic_distributions: Optional[dict[str, float]] = None,
    ) -> None:
        """Compute population-level prior from the full corpus.

        Should be called during initialization/warm-up with the
        full article corpus.

        Args:
            all_embeddings: All article embeddings in the corpus.
            topic_distributions: Aggregate topic → score mapping.
        """
        if all_embeddings:
            # Population embedding = average of all article embeddings
            pop_emb = np.mean(all_embeddings, axis=0).astype(np.float32)
            norm = np.linalg.norm(pop_emb)
            if norm > 0:
                pop_emb /= norm
            self.population_embedding = pop_emb
            logger.info(
                f"Population prior computed from {len(all_embeddings)} embeddings"
            )

        if topic_distributions:
            self.population_topic_dist = topic_distributions

    def get_user_maturity_level(self, interaction_count: int) -> str:
        """Categorize user by interaction maturity.

        Useful for logging, monitoring, and A/B test segmentation.
        """
        if interaction_count == 0:
            return "new"
        elif interaction_count < self.min_interactions:
            return "cold"
        elif interaction_count < 20:
            return "warming"
        elif interaction_count < 100:
            return "active"
        else:
            return "established"

    @property
    def stats(self) -> dict:
        return {
            "blend_beta": self.blend_beta,
            "min_interactions": self.min_interactions,
            "exploration_rate": self.exploration_rate,
            "has_population_embedding": self.population_embedding is not None,
            "population_topics": len(self.population_topic_dist),
        }
