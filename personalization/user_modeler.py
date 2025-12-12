"""
User Modeler — builds and maintains user interest representations.

Computes user embeddings incrementally from interaction history,
manages interest decay over time, and blends with cold-start priors
for new/low-activity users.

Key design: user embedding is a time-decay weighted average of read
article embeddings, updated incrementally (not recomputed from scratch).

Privacy constraint: the raw user embedding lives only on L1 (device).
Only the DP-noised version is sent server-side for collaborative signals.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Optional

import numpy as np

from data.schema import UserProfile

logger = logging.getLogger(__name__)


class UserModeler:
    """Compute and maintain user interest embeddings.

    Supports three modes:
      1. Full recomputation (from all history)
      2. Incremental update (fold in one new interaction)
      3. Cold-start blended (Bayesian prior + emerging signal)

    Args:
        embedding_dim: Dimensionality of article/user embeddings.
        decay_lambda: Hourly decay rate for time-weighted averaging.
        max_history_for_embedding: Cap on articles used for embedding.
        momentum: EMA momentum for incremental updates (0.9 = slow adapt).
    """

    def __init__(
        self,
        embedding_dim: int = 384,
        decay_lambda: float = 0.1,
        max_history_for_embedding: int = 100,
        momentum: float = 0.9,
    ):
        self.embedding_dim = embedding_dim
        self.decay_lambda = decay_lambda
        self.max_history = max_history_for_embedding
        self.momentum = momentum
        self._update_count: int = 0

    def compute_full_embedding(
        self,
        article_embeddings: list[np.ndarray],
        timestamps: Optional[list[float]] = None,
        reference_time: Optional[float] = None,
    ) -> np.ndarray:
        """Compute user embedding from full article history.

        Uses exponential time decay: user_vec = Σ(w_i * article_vec_i)
        where w_i = exp(-λ * hours_since_interaction).

        Args:
            article_embeddings: Embeddings of articles the user read.
            timestamps: Interaction timestamps (epoch seconds).
            reference_time: Current time (defaults to now).

        Returns:
            Normalized user embedding [embedding_dim].
        """
        if not article_embeddings:
            return np.zeros(self.embedding_dim, dtype=np.float32)

        # Cap history
        embeddings = article_embeddings[: self.max_history]
        vectors = np.array(embeddings, dtype=np.float32)

        if timestamps and len(timestamps) >= len(embeddings):
            ts = timestamps[: len(embeddings)]
            ref = reference_time or max(ts)
            hours_since = np.array(
                [(ref - t) / 3600.0 for t in ts], dtype=np.float32
            )
            weights = np.exp(-self.decay_lambda * np.maximum(hours_since, 0))
        else:
            # Position-based decay (most recent = index 0)
            n = len(embeddings)
            weights = np.exp(
                -self.decay_lambda * np.arange(n, dtype=np.float32)
            )

        # Normalize weights
        total_weight = weights.sum()
        if total_weight > 0:
            weights /= total_weight

        # Weighted average
        user_vec = np.average(vectors, axis=0, weights=weights)

        # L2 normalize
        norm = np.linalg.norm(user_vec)
        if norm > 0:
            user_vec /= norm

        return user_vec.astype(np.float32)

    def incremental_update(
        self,
        current_embedding: np.ndarray,
        new_article_embedding: np.ndarray,
        interaction_count: int,
    ) -> np.ndarray:
        """Incrementally update user embedding with a new interaction.

        Uses exponential moving average so the update cost is O(d) instead
        of O(n*d) for full recomputation.

        Adaptive momentum: early interactions have more impact (low momentum),
        established users change slowly (high momentum).

        Args:
            current_embedding: Current user embedding.
            new_article_embedding: Embedding of newly read article.
            interaction_count: Total interactions so far (for adaptive momentum).

        Returns:
            Updated user embedding (normalized).
        """
        # Adaptive momentum: more interactions → slower adaptation
        adaptive_momentum = min(
            self.momentum,
            1.0 - 1.0 / (interaction_count + 1),
        )

        # EMA update
        updated = (
            adaptive_momentum * current_embedding
            + (1 - adaptive_momentum) * new_article_embedding
        )

        # Normalize
        norm = np.linalg.norm(updated)
        if norm > 0:
            updated /= norm

        self._update_count += 1
        return updated.astype(np.float32)

    def update_category_engagement(
        self,
        profile: UserProfile,
        category: str,
        engagement_signal: float = 1.0,
        decay_factor: float = 0.95,
    ) -> None:
        """Update category engagement scores with decay.

        All existing categories decay slightly, the interacted category
        gets a boost. This naturally lets stale interests fade.

        Args:
            profile: User profile to update.
            category: Category of the interacted article.
            engagement_signal: Strength of engagement (1.0 = click, 2.0 = long read).
            decay_factor: Decay applied to all other categories.
        """
        # Decay all existing
        for cat in profile.category_engagement:
            profile.category_engagement[cat] *= decay_factor

        # Boost interacted category
        current = profile.category_engagement.get(category, 0.0)
        profile.category_engagement[category] = min(
            current + engagement_signal * 0.1, 1.0
        )

        # Prune near-zero categories
        profile.category_engagement = {
            cat: score
            for cat, score in profile.category_engagement.items()
            if score > 0.01
        }

    def update_entity_affinity(
        self,
        profile: UserProfile,
        entities: list[tuple[str, float]],
        decay_factor: float = 0.98,
        max_entities: int = 200,
    ) -> None:
        """Update entity affinity scores.

        Args:
            profile: User profile to update.
            entities: List of (entity_id, confidence) pairs from the read article.
            decay_factor: Decay for all existing entities.
            max_entities: Maximum entities to track.
        """
        # Decay existing
        for eid in profile.entity_affinity:
            profile.entity_affinity[eid] *= decay_factor

        # Boost interacted entities
        for eid, confidence in entities:
            current = profile.entity_affinity.get(eid, 0.0)
            profile.entity_affinity[eid] = min(
                current + confidence * 0.1, 1.0
            )

        # Prune low-affinity and cap size
        if len(profile.entity_affinity) > max_entities:
            sorted_entities = sorted(
                profile.entity_affinity.items(),
                key=lambda x: x[1],
                reverse=True,
            )
            profile.entity_affinity = dict(sorted_entities[:max_entities])

        # Remove near-zero
        profile.entity_affinity = {
            eid: score
            for eid, score in profile.entity_affinity.items()
            if score > 0.005
        }

    def update_profile_from_interaction(
        self,
        profile: UserProfile,
        article_embedding: np.ndarray,
        article_category: str,
        article_entities: list[tuple[str, float]],
        article_id: str,
    ) -> np.ndarray:
        """Full profile update from a single interaction.

        Updates embedding, category engagement, entity affinity,
        history, and suppression list.

        Returns:
            Updated user embedding.
        """
        # Update embedding
        current_emb = profile.get_embedding_numpy()
        if current_emb is None:
            current_emb = np.zeros(self.embedding_dim, dtype=np.float32)

        new_emb = self.incremental_update(
            current_emb, article_embedding, profile.interaction_count
        )
        profile.embedding = new_emb.tolist()
        profile.embedding_dimension = self.embedding_dim

        # Update category engagement
        self.update_category_engagement(profile, article_category)

        # Update entity affinity
        self.update_entity_affinity(profile, article_entities)

        # Update history
        if article_id not in profile.suppressed_article_ids:
            profile.history_article_ids.insert(0, article_id)
            profile.history_article_ids = profile.history_article_ids[:200]
            profile.suppressed_article_ids.add(article_id)

        profile.interaction_count += 1

        return new_emb

    def compute_interest_diversity(self, profile: UserProfile) -> float:
        """Compute how diverse the user's interests are.

        Uses entropy of category engagement. Higher entropy = more diverse.
        Useful for deciding recommendation diversity parameters.

        Returns:
            Normalized interest diversity score (0 = single-topic, 1 = uniform).
        """
        engagements = list(profile.category_engagement.values())
        if not engagements:
            return 0.0

        total = sum(engagements)
        if total == 0:
            return 0.0

        probs = [e / total for e in engagements]
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)

        # Normalize by max possible entropy
        max_entropy = math.log2(len(probs)) if len(probs) > 1 else 1.0
        return entropy / max_entropy if max_entropy > 0 else 0.0

    @property
    def stats(self) -> dict:
        return {
            "embedding_dim": self.embedding_dim,
            "decay_lambda": self.decay_lambda,
            "momentum": self.momentum,
            "max_history": self.max_history,
            "total_updates": self._update_count,
        }
