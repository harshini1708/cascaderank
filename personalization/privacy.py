"""
Differential Privacy for user embeddings.

When the user's interest embedding needs to leave the device (for
collaborative filtering or server-side retrieval), we add calibrated
Gaussian noise to satisfy (ε, δ)-differential privacy.

This follows the on-device personalization pattern where ML models
produce personalization signals that are noised before being shared
with the server.

Key concept: the noise magnitude is calibrated to the embedding's
sensitivity (how much one interaction can change the vector) and
the desired privacy budget (ε).

Privacy budget tracking: each time a noised vector is sent, we
deduct from the user's privacy budget. Once exhausted, we fall
back to population-level signals only.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from data.schema import UserProfile

logger = logging.getLogger(__name__)


class DifferentialPrivacy:
    """Differential privacy module for user embeddings.

    Adds calibrated Gaussian noise to user embeddings before
    they leave the device, satisfying (ε, δ)-DP.

    The Gaussian mechanism adds noise ~ N(0, σ²I) where:
      σ = sensitivity * sqrt(2 * ln(1.25/δ)) / ε

    Sensitivity = max ‖embedding_change‖₂ from one interaction.
    Since embeddings are L2-normalized, sensitivity ≤ 2.0 (worst case).

    Args:
        epsilon: Privacy parameter (smaller = more privacy, more noise).
        delta: Failure probability (default: 1e-5).
        sensitivity: L2 sensitivity of the embedding (default: 2.0).
        max_epsilon_budget: Max cumulative ε before falling back to population.
        clip_norm: Max L2 norm for embeddings (for sensitivity bounding).
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        sensitivity: float = 2.0,
        max_epsilon_budget: float = 10.0,
        clip_norm: float = 1.0,
    ):
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity
        self.max_epsilon_budget = max_epsilon_budget
        self.clip_norm = clip_norm

        # Compute noise scale
        self.sigma = self._compute_sigma()
        logger.info(
            f"DP initialized: ε={epsilon}, δ={delta}, σ={self.sigma:.4f}"
        )

    def _compute_sigma(self) -> float:
        """Compute Gaussian noise standard deviation.

        σ = sensitivity * sqrt(2 * ln(1.25/δ)) / ε
        """
        import math

        return (
            self.sensitivity
            * math.sqrt(2 * math.log(1.25 / self.delta))
            / self.epsilon
        )

    def add_noise(
        self,
        embedding: np.ndarray,
        profile: Optional[UserProfile] = None,
    ) -> Optional[np.ndarray]:
        """Add calibrated Gaussian noise to a user embedding.

        If a profile is provided, checks and decrements the privacy
        budget. Returns None if budget is exhausted.

        Args:
            embedding: Raw user embedding (from L1/device).
            profile: User profile for budget tracking.

        Returns:
            Noised embedding, or None if budget exhausted.
        """
        # Check privacy budget
        if profile and profile.epsilon_spent >= self.max_epsilon_budget:
            logger.warning(
                f"Privacy budget exhausted for user {profile.user_id}. "
                f"Using population embedding only."
            )
            return None

        # Clip embedding norm (bound sensitivity)
        clipped = self._clip_embedding(embedding)

        # Add Gaussian noise
        noise = np.random.normal(0, self.sigma, size=clipped.shape).astype(
            np.float32
        )
        noised = clipped + noise

        # Re-normalize (optional but helps downstream similarity search)
        norm = np.linalg.norm(noised)
        if norm > 0:
            noised /= norm

        # Track budget
        if profile:
            profile.epsilon_spent += self.epsilon
            logger.debug(
                f"User {profile.user_id}: ε_spent={profile.epsilon_spent:.1f}/"
                f"{self.max_epsilon_budget}"
            )

        return noised.astype(np.float32)

    def _clip_embedding(self, embedding: np.ndarray) -> np.ndarray:
        """Clip embedding to bounded L2 norm.

        This is necessary for the sensitivity guarantee. If the
        embedding is already normalized, this is a no-op.
        """
        norm = np.linalg.norm(embedding)
        if norm > self.clip_norm:
            return embedding * (self.clip_norm / norm)
        return embedding

    def estimate_utility_loss(self, embedding_dim: int) -> dict[str, float]:
        """Estimate how much utility is lost due to noise.

        Returns metrics showing the expected impact of DP noise on
        embedding similarity and retrieval quality.
        """
        # Expected noise magnitude
        expected_noise_norm = self.sigma * np.sqrt(embedding_dim)

        # Expected cosine similarity between original and noised
        # For unit vectors with Gaussian noise: E[cos(x, x+n)] ≈ 1 / sqrt(1 + σ²d)
        expected_cosine = 1.0 / np.sqrt(1.0 + self.sigma**2 * embedding_dim)

        # Signal-to-noise ratio
        snr = self.clip_norm / expected_noise_norm

        return {
            "epsilon": self.epsilon,
            "delta": self.delta,
            "sigma": round(self.sigma, 4),
            "expected_noise_l2": round(float(expected_noise_norm), 4),
            "expected_cosine_preservation": round(float(expected_cosine), 4),
            "signal_to_noise_ratio": round(float(snr), 4),
            "embedding_dim": embedding_dim,
        }

    def recommend_epsilon(
        self,
        target_cosine_preservation: float = 0.9,
        embedding_dim: int = 384,
    ) -> float:
        """Recommend ε value for a target cosine preservation.

        Useful for tuning: if you want to preserve 90% of the cosine
        similarity between original and noised embeddings, this tells
        you what ε to use.

        Args:
            target_cosine_preservation: Desired E[cos(x, x+noise)].
            embedding_dim: Dimensionality.

        Returns:
            Recommended ε value.
        """
        import math

        # cos ≈ 1 / sqrt(1 + σ²d)
        # σ = sensitivity * sqrt(2 * ln(1.25/δ)) / ε
        # Solving for ε:
        target_sigma_sq = (1.0 / target_cosine_preservation**2 - 1.0) / embedding_dim
        target_sigma = math.sqrt(max(target_sigma_sq, 1e-10))

        recommended_eps = (
            self.sensitivity
            * math.sqrt(2 * math.log(1.25 / self.delta))
            / target_sigma
        )

        return round(recommended_eps, 2)

    def get_privacy_report(self, profile: UserProfile) -> dict:
        """Generate a privacy report for a user.

        Summarizes how much privacy budget has been used and
        remaining capacity.
        """
        remaining = max(0, self.max_epsilon_budget - profile.epsilon_spent)
        remaining_queries = int(remaining / self.epsilon) if self.epsilon > 0 else 0

        return {
            "user_id": profile.user_id,
            "epsilon_per_query": self.epsilon,
            "epsilon_spent": round(profile.epsilon_spent, 2),
            "epsilon_remaining": round(remaining, 2),
            "max_budget": self.max_epsilon_budget,
            "budget_utilization": round(
                profile.epsilon_spent / self.max_epsilon_budget, 2
            ),
            "remaining_queries": remaining_queries,
            "is_exhausted": profile.epsilon_spent >= self.max_epsilon_budget,
        }

    @property
    def stats(self) -> dict:
        return {
            "epsilon": self.epsilon,
            "delta": self.delta,
            "sigma": round(self.sigma, 4),
            "sensitivity": self.sensitivity,
            "max_budget": self.max_epsilon_budget,
            "clip_norm": self.clip_norm,
        }
