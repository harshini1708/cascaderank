"""
Hybrid Retriever — merges candidates from all retrieval sources.

Runs ANN, Popularity, and Editorial retrievers concurrently, then
interleaves, deduplicates, and tags candidates with their source.

This produces the ~1000-candidate pool that feeds into Stage 2 ranking.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

from data.schema import Candidate, CandidateSource, UserProfile
from retrieval.ann_retriever import ANNRetriever
from retrieval.editorial_retriever import EditorialRetriever
from retrieval.popularity_retriever import PopularityRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Hybrid candidate generation from multiple sources.

    Runs three retrieval paths concurrently, merges the results,
    deduplicates (respecting dedup clusters), and tags each candidate
    with its source.

    Args:
        ann_retriever: ANN retrieval instance.
        popularity_retriever: Popularity retrieval instance.
        editorial_retriever: Editorial retrieval instance.
        ann_k: Candidates from ANN path.
        popularity_k: Candidates from popularity path.
        editorial_k: Candidates from editorial path.
        total_k: Maximum total candidates after merge.
        dedup_clusters: article_id → cluster canonical_id mapping.
    """

    def __init__(
        self,
        ann_retriever: Optional[ANNRetriever] = None,
        popularity_retriever: Optional[PopularityRetriever] = None,
        editorial_retriever: Optional[EditorialRetriever] = None,
        ann_k: int = 500,
        popularity_k: int = 200,
        editorial_k: int = 50,
        total_k: int = 1000,
        dedup_clusters: Optional[dict[str, str]] = None,
    ):
        self.ann = ann_retriever or ANNRetriever()
        self.popularity = popularity_retriever or PopularityRetriever()
        self.editorial = editorial_retriever or EditorialRetriever()
        self.ann_k = ann_k
        self.popularity_k = popularity_k
        self.editorial_k = editorial_k
        self.total_k = total_k
        self.dedup_clusters = dedup_clusters or {}
        self._executor = ThreadPoolExecutor(max_workers=3)

    async def retrieve(
        self,
        user_profile: UserProfile,
        user_embedding: Optional[np.ndarray] = None,
        exclude_ids: Optional[set[str]] = None,
    ) -> list[Candidate]:
        """Retrieve candidates from all sources concurrently.

        Args:
            user_profile: User profile for personalization.
            user_embedding: Pre-computed user interest vector.
            exclude_ids: Articles to exclude (already seen).

        Returns:
            Merged, deduplicated list of candidates with source tags.
        """
        start = time.perf_counter()
        exclude = set(exclude_ids or set())
        exclude.update(user_profile.suppressed_article_ids)

        loop = asyncio.get_event_loop()
        tasks = {}

        # ANN retrieval (needs user embedding)
        if user_embedding is not None:
            tasks["ann"] = loop.run_in_executor(
                self._executor,
                lambda: self.ann.retrieve(user_embedding, self.ann_k, exclude),
            )

        # Popularity retrieval
        tasks["popularity"] = loop.run_in_executor(
            self._executor,
            lambda: self.popularity.retrieve(self.popularity_k, exclude),
        )

        # Editorial retrieval
        tasks["editorial"] = loop.run_in_executor(
            self._executor,
            lambda: self.editorial.retrieve(self.editorial_k, exclude),
        )

        # Await all
        results: dict[str, list[Candidate]] = {}
        for name, task in tasks.items():
            try:
                results[name] = await task
            except Exception as e:
                logger.error(f"Retrieval path '{name}' failed: {e}")
                results[name] = []

        # Merge and deduplicate
        merged = self._merge_candidates(results)

        latency_ms = (time.perf_counter() - start) * 1000
        source_counts = {}
        for c in merged:
            src = c.source.value
            source_counts[src] = source_counts.get(src, 0) + 1

        logger.info(
            f"Hybrid retrieval: {len(merged)} candidates in {latency_ms:.0f}ms "
            f"(sources: {source_counts})"
        )
        return merged

    def retrieve_sync(
        self,
        user_profile: UserProfile,
        user_embedding: Optional[np.ndarray] = None,
        exclude_ids: Optional[set[str]] = None,
    ) -> list[Candidate]:
        """Synchronous version of retrieve (for non-async contexts)."""
        start = time.perf_counter()
        exclude = set(exclude_ids or set())
        exclude.update(user_profile.suppressed_article_ids)

        results: dict[str, list[Candidate]] = {}

        # ANN
        if user_embedding is not None:
            try:
                results["ann"] = self.ann.retrieve(
                    user_embedding, self.ann_k, exclude
                )
            except Exception as e:
                logger.error(f"ANN retrieval failed: {e}")
                results["ann"] = []

        # Popularity
        try:
            results["popularity"] = self.popularity.retrieve(
                self.popularity_k, exclude
            )
        except Exception as e:
            logger.error(f"Popularity retrieval failed: {e}")
            results["popularity"] = []

        # Editorial
        try:
            results["editorial"] = self.editorial.retrieve(
                self.editorial_k, exclude
            )
        except Exception as e:
            logger.error(f"Editorial retrieval failed: {e}")
            results["editorial"] = []

        merged = self._merge_candidates(results)

        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(f"Hybrid retrieval (sync): {len(merged)} in {latency_ms:.0f}ms")
        return merged

    def _merge_candidates(
        self,
        source_results: dict[str, list[Candidate]],
    ) -> list[Candidate]:
        """Merge candidates from multiple sources with dedup.

        Deduplication:
          - If two candidates are in the same dedup cluster, keep only
            the one with the higher retrieval score.
          - Prefer editorial picks over algorithmic suggestions.

        Returns:
            Deduplicated candidate list, capped at total_k.
        """
        # Collect all candidates
        all_candidates: list[Candidate] = []
        for name, candidates in source_results.items():
            all_candidates.extend(candidates)

        # Deduplicate by article_id (keep first occurrence = highest priority)
        seen_ids: set[str] = set()
        seen_clusters: set[str] = set()
        deduplicated: list[Candidate] = []

        # Priority order: editorial first, then by score
        # Sort: editorial first, then by retrieval_score descending
        all_candidates.sort(
            key=lambda c: (
                c.source == CandidateSource.EDITORIAL,  # True sorts after False
                c.retrieval_score,
            ),
            reverse=True,
        )

        for candidate in all_candidates:
            aid = candidate.article_id

            # Skip exact duplicates
            if aid in seen_ids:
                continue

            # Skip dedup cluster duplicates (keep canonical)
            cluster_id = self.dedup_clusters.get(aid)
            if cluster_id and cluster_id in seen_clusters:
                continue

            seen_ids.add(aid)
            if cluster_id:
                seen_clusters.add(cluster_id)
            deduplicated.append(candidate)

            if len(deduplicated) >= self.total_k:
                break

        return deduplicated

    def set_dedup_clusters(self, clusters: dict[str, str]) -> None:
        """Update dedup cluster mappings.

        Args:
            clusters: article_id → canonical article_id mapping.
        """
        self.dedup_clusters = clusters

    @property
    def stats(self) -> dict:
        return {
            "retriever": "hybrid",
            "total_k": self.total_k,
            "ann": self.ann.stats,
            "popularity": self.popularity.stats,
            "editorial": self.editorial.stats,
            "dedup_clusters": len(self.dedup_clusters),
        }
