"""
Popularity Retriever — trending/recency-based candidate generation.

Pulls top articles from Redis sorted sets, weighted by recency.
Ensures each major topic category has representation in the results.

Score formula: score = click_count * exp(-λ * hours_since_publish)

Stage 1 retrieval path — produces ~200 candidates.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Optional

import numpy as np

from cache.l3_redis import RedisCache
from data.schema import Candidate, CandidateSource

logger = logging.getLogger(__name__)

# Default categories to ensure representation
DEFAULT_CATEGORIES = [
    "news", "sports", "finance", "entertainment", "technology",
    "lifestyle", "health", "politics", "opinion", "science",
]


class PopularityRetriever:
    """Trending/recency-based candidate retrieval.

    Retrieves popular articles from Redis sorted sets, with time-decay
    weighting to ensure freshness. Ensures category diversity by pulling
    candidates from each major category.

    Args:
        redis_cache: Redis cache instance (for sorted set access).
        default_k: Default number of candidates.
        decay_lambda: Time-decay rate (higher = faster decay).
        categories: Categories to ensure representation.
        per_category_min: Minimum candidates per category.
    """

    def __init__(
        self,
        redis_cache: Optional[RedisCache] = None,
        default_k: int = 200,
        decay_lambda: float = 0.05,
        categories: Optional[list[str]] = None,
        per_category_min: int = 10,
    ):
        self.redis = redis_cache or RedisCache()
        self.default_k = default_k
        self.decay_lambda = decay_lambda
        self.categories = categories or DEFAULT_CATEGORIES
        self.per_category_min = per_category_min

        # In-memory fallback popularity index
        self._fallback_popularity: dict[str, float] = {}
        self._article_categories: dict[str, str] = {}
        self._article_timestamps: dict[str, float] = {}

    def retrieve(
        self,
        k: Optional[int] = None,
        exclude_ids: Optional[set[str]] = None,
        reference_time: Optional[float] = None,
    ) -> list[Candidate]:
        """Retrieve popular candidates.

        Tries Redis first, falls back to in-memory index.

        Args:
            k: Number of candidates.
            exclude_ids: Article IDs to exclude.
            reference_time: Current time for recency scoring.

        Returns:
            List of Candidate objects.
        """
        k = k or self.default_k
        start = time.perf_counter()
        ref_time = reference_time or time.time()

        candidates: list[Candidate] = []
        seen_ids: set[str] = set(exclude_ids or [])

        # Try global popularity from Redis
        if self.redis.is_connected:
            candidates = self._retrieve_from_redis(k, seen_ids, ref_time)
        
        # Fallback to in-memory if not enough candidates
        if len(candidates) < k:
            remaining = k - len(candidates)
            seen_ids.update(c.article_id for c in candidates)
            fallback = self._retrieve_from_memory(remaining, seen_ids, ref_time)
            candidates.extend(fallback)

        latency_ms = (time.perf_counter() - start) * 1000
        logger.debug(
            f"Popularity retrieval: {len(candidates)} candidates in {latency_ms:.1f}ms"
        )
        return candidates[:k]

    def _retrieve_from_redis(
        self,
        k: int,
        exclude_ids: set[str],
        reference_time: float,
    ) -> list[Candidate]:
        """Retrieve from Redis sorted sets with category diversity."""
        candidates: list[Candidate] = []

        # Pull from global set
        global_popular = self.redis.get_popular_articles("global", limit=k * 2)
        for article_id, raw_score in global_popular:
            if article_id in exclude_ids:
                continue
            # Apply time decay
            pub_time = self._article_timestamps.get(article_id, reference_time)
            hours = max(0, (reference_time - pub_time) / 3600.0)
            score = raw_score * math.exp(-self.decay_lambda * hours)

            candidates.append(
                Candidate(
                    article_id=article_id,
                    source=CandidateSource.POPULARITY,
                    retrieval_score=score,
                )
            )
            exclude_ids.add(article_id)

        # Ensure category representation
        for category in self.categories:
            cat_popular = self.redis.get_popular_articles(
                category, limit=self.per_category_min
            )
            for article_id, raw_score in cat_popular:
                if article_id in exclude_ids:
                    continue
                candidates.append(
                    Candidate(
                        article_id=article_id,
                        source=CandidateSource.POPULARITY,
                        retrieval_score=raw_score * 0.8,  # Slight penalty vs. global
                    )
                )
                exclude_ids.add(article_id)

        # Sort by score
        candidates.sort(key=lambda c: c.retrieval_score, reverse=True)
        return candidates

    def _retrieve_from_memory(
        self,
        k: int,
        exclude_ids: set[str],
        reference_time: float,
    ) -> list[Candidate]:
        """Retrieve from in-memory fallback index."""
        scored_articles: list[tuple[str, float]] = []

        for article_id, base_score in self._fallback_popularity.items():
            if article_id in exclude_ids:
                continue
            pub_time = self._article_timestamps.get(article_id, reference_time)
            hours = max(0, (reference_time - pub_time) / 3600.0)
            score = base_score * math.exp(-self.decay_lambda * hours)
            scored_articles.append((article_id, score))

        scored_articles.sort(key=lambda x: x[1], reverse=True)

        return [
            Candidate(
                article_id=aid,
                source=CandidateSource.POPULARITY,
                retrieval_score=score,
            )
            for aid, score in scored_articles[:k]
        ]

    def build_popularity_index(
        self,
        article_click_counts: dict[str, int],
        article_categories: dict[str, str],
        article_timestamps: Optional[dict[str, float]] = None,
    ) -> None:
        """Build the in-memory popularity index from click data.

        Also populates Redis sorted sets if connected.

        Args:
            article_click_counts: article_id → click count.
            article_categories: article_id → category.
            article_timestamps: article_id → publish time (epoch).
        """
        self._fallback_popularity = {
            aid: float(count) for aid, count in article_click_counts.items()
        }
        self._article_categories = article_categories
        self._article_timestamps = article_timestamps or {}

        # Also push to Redis
        if self.redis.is_connected:
            for aid, count in article_click_counts.items():
                category = article_categories.get(aid, "unknown")
                self.redis.increment_popularity(aid, category, float(count))

        logger.info(
            f"Popularity index built: {len(article_click_counts)} articles "
            f"across {len(set(article_categories.values()))} categories"
        )

    @property
    def stats(self) -> dict:
        return {
            "retriever": "popularity",
            "default_k": self.default_k,
            "index_size": len(self._fallback_popularity),
            "categories": len(self.categories),
            "redis_connected": self.redis.is_connected,
        }
