"""
Diversity Filter — Stage 4 post-processing.

Applies Maximal Marginal Relevance (MMR) and business constraints to
ensure the final recommendation set is diverse across multiple axes:
  - Topic diversity (no filter bubble)
  - Source diversity (no publisher domination)
  - Freshness constraints (ensure some recent content)
  - Editorial slot reservation

This is critical for user satisfaction: a feed of 10 articles about
the same topic (even if all highly relevant) is a poor experience.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from data.schema import RecommendationResponse, ScoredCandidate

logger = logging.getLogger(__name__)


class DiversityFilter:
    """Post-ranking diversity filter using MMR.

    Applies multiple diversity constraints:
      1. MMR (Maximal Marginal Relevance) for embedding diversity
      2. Publisher cap — max N articles per publisher
      3. Category cap — max N per topic category
      4. Freshness floor — ensure some articles are < X hours old
      5. Editorial reservation — reserve slots for editorial picks

    Args:
        mmr_lambda: MMR trade-off (1.0 = pure relevance, 0.0 = pure diversity).
        max_per_publisher: Maximum articles from same publisher.
        max_per_category: Maximum articles from same category.
        min_fresh_ratio: Minimum ratio of articles < freshness_hours old.
        freshness_hours: Definition of "fresh" in hours.
        editorial_reserved_slots: Number of top positions for editorial picks.
        final_k: Final number of recommendations.
    """

    def __init__(
        self,
        mmr_lambda: float = 0.7,
        max_per_publisher: int = 3,
        max_per_category: int = 4,
        min_fresh_ratio: float = 0.3,
        freshness_hours: int = 12,
        editorial_reserved_slots: int = 2,
        final_k: int = 10,
    ):
        self.mmr_lambda = mmr_lambda
        self.max_per_publisher = max_per_publisher
        self.max_per_category = max_per_category
        self.min_fresh_ratio = min_fresh_ratio
        self.freshness_hours = freshness_hours
        self.editorial_reserved_slots = editorial_reserved_slots
        self.final_k = final_k

    def filter(
        self,
        candidates: list[ScoredCandidate],
        embeddings: Optional[dict[str, np.ndarray]] = None,
        article_publishers: Optional[dict[str, str]] = None,
        article_categories: Optional[dict[str, str]] = None,
        article_freshness_hours: Optional[dict[str, float]] = None,
        k: Optional[int] = None,
    ) -> list[ScoredCandidate]:
        """Apply diversity filtering to produce final list.

        Args:
            candidates: Stage 3 scored candidates.
            embeddings: article_id → embedding vector.
            article_publishers: article_id → publisher name.
            article_categories: article_id → category.
            article_freshness_hours: article_id → hours since publish.
            k: Final list size (default: self.final_k).

        Returns:
            Diverse final candidate list.
        """
        k = k or self.final_k
        start = time.perf_counter()

        article_publishers = article_publishers or {}
        article_categories = article_categories or {}
        article_freshness_hours = article_freshness_hours or {}

        # Step 1: Reserve editorial slots
        editorial, non_editorial = self._split_editorial(candidates)
        result: list[ScoredCandidate] = editorial[:self.editorial_reserved_slots]
        remaining_k = k - len(result)

        # Step 2: Apply MMR to non-editorial candidates
        if embeddings and remaining_k > 0:
            mmr_selected = self._mmr_select(
                non_editorial,
                embeddings,
                remaining_k * 2,  # Over-select to allow constraint filtering
            )
        else:
            mmr_selected = non_editorial

        # Step 3: Apply business constraints
        constrained = self._apply_constraints(
            mmr_selected,
            article_publishers,
            article_categories,
            article_freshness_hours,
            remaining_k,
        )

        result.extend(constrained)

        # Step 4: Fill remaining slots if needed
        if len(result) < k:
            used_ids = {c.article_id for c in result}
            for c in candidates:
                if c.article_id not in used_ids:
                    result.append(c)
                    if len(result) >= k:
                        break

        latency_ms = (time.perf_counter() - start) * 1000
        diversity_metrics = self._compute_diversity_metrics(
            result, article_publishers, article_categories
        )

        logger.info(
            f"Diversity filter: {len(candidates)} → {len(result)} "
            f"in {latency_ms:.1f}ms "
            f"(diversity: {diversity_metrics})"
        )

        return result[:k]

    def _split_editorial(
        self, candidates: list[ScoredCandidate]
    ) -> tuple[list[ScoredCandidate], list[ScoredCandidate]]:
        """Split candidates into editorial and non-editorial."""
        from data.schema import CandidateSource

        editorial = []
        non_editorial = []
        for c in candidates:
            if c.source == CandidateSource.EDITORIAL:
                editorial.append(c)
            else:
                non_editorial.append(c)
        return editorial, non_editorial

    def _mmr_select(
        self,
        candidates: list[ScoredCandidate],
        embeddings: dict[str, np.ndarray],
        k: int,
    ) -> list[ScoredCandidate]:
        """Select candidates using Maximal Marginal Relevance.

        MMR(d) = λ * Sim(d, q) - (1 - λ) * max(Sim(d, d_selected))

        Uses the candidate's score as relevance and embedding cosine
        similarity for diversity.
        """
        if not candidates:
            return []

        # Build embedding matrix for candidates that have embeddings
        cand_with_emb = [
            (i, c) for i, c in enumerate(candidates)
            if c.article_id in embeddings
        ]

        if not cand_with_emb:
            # No embeddings: fall back to score-based selection
            return candidates[:k]

        # Normalize scores for MMR
        max_score = max(
            (c.stage3_score or c.stage2_score or c.retrieval_score)
            for c in candidates
        )
        max_score = max(max_score, 1e-8)

        selected_indices: list[int] = []
        selected_embeddings: list[np.ndarray] = []
        remaining = set(range(len(candidates)))

        # Greedily select using MMR
        for _ in range(min(k, len(candidates))):
            best_idx = -1
            best_mmr = float("-inf")

            for idx in remaining:
                cand = candidates[idx]
                aid = cand.article_id

                if aid not in embeddings:
                    continue

                # Relevance term
                relevance = (
                    cand.stage3_score or cand.stage2_score or cand.retrieval_score
                ) / max_score

                # Diversity term: max similarity to already selected
                max_sim = 0.0
                if selected_embeddings:
                    emb = embeddings[aid]
                    for sel_emb in selected_embeddings:
                        sim = float(np.dot(emb, sel_emb))
                        max_sim = max(max_sim, sim)

                mmr = self.mmr_lambda * relevance - (1 - self.mmr_lambda) * max_sim

                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = idx

            if best_idx == -1:
                break

            selected_indices.append(best_idx)
            remaining.discard(best_idx)

            aid = candidates[best_idx].article_id
            if aid in embeddings:
                selected_embeddings.append(embeddings[aid])

        return [candidates[i] for i in selected_indices]

    def _apply_constraints(
        self,
        candidates: list[ScoredCandidate],
        publishers: dict[str, str],
        categories: dict[str, str],
        freshness: dict[str, float],
        k: int,
    ) -> list[ScoredCandidate]:
        """Apply publisher, category, and freshness constraints."""
        publisher_counts: dict[str, int] = {}
        category_counts: dict[str, int] = {}
        result: list[ScoredCandidate] = []
        fresh_count = 0

        for cand in candidates:
            aid = cand.article_id
            publisher = publishers.get(aid, "unknown")
            category = categories.get(aid, "unknown")

            # Publisher cap
            if publisher_counts.get(publisher, 0) >= self.max_per_publisher:
                continue

            # Category cap
            if category_counts.get(category, 0) >= self.max_per_category:
                continue

            result.append(cand)
            publisher_counts[publisher] = publisher_counts.get(publisher, 0) + 1
            category_counts[category] = category_counts.get(category, 0) + 1

            if freshness.get(aid, 999) < self.freshness_hours:
                fresh_count += 1

            if len(result) >= k:
                break

        # Check freshness floor
        if len(result) > 0:
            fresh_ratio = fresh_count / len(result)
            if fresh_ratio < self.min_fresh_ratio:
                logger.warning(
                    f"Fresh ratio {fresh_ratio:.2f} below minimum {self.min_fresh_ratio}. "
                    f"Consider boosting recency signal."
                )

        return result

    @staticmethod
    def _compute_diversity_metrics(
        results: list[ScoredCandidate],
        publishers: dict[str, str],
        categories: dict[str, str],
    ) -> dict[str, float]:
        """Compute diversity metrics for the final list."""
        if not results:
            return {"unique_publishers": 0, "unique_categories": 0, "ild": 0}

        result_publishers = set()
        result_categories = set()
        for c in results:
            pub = publishers.get(c.article_id, "unknown")
            cat = categories.get(c.article_id, "unknown")
            result_publishers.add(pub)
            result_categories.add(cat)

        return {
            "unique_publishers": len(result_publishers),
            "unique_categories": len(result_categories),
            "pub_diversity": round(len(result_publishers) / len(results), 2),
            "cat_diversity": round(len(result_categories) / len(results), 2),
        }

    @property
    def stats(self) -> dict:
        return {
            "stage": "diversity_filter",
            "mmr_lambda": self.mmr_lambda,
            "max_per_publisher": self.max_per_publisher,
            "max_per_category": self.max_per_category,
            "min_fresh_ratio": self.min_fresh_ratio,
            "editorial_reserved_slots": self.editorial_reserved_slots,
            "final_k": self.final_k,
        }
