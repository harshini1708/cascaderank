"""
ANN Retriever — FAISS-based approximate nearest neighbor retrieval.

Queries the FAISS index with the user's interest embedding to find the
top-K most similar articles. The user embedding is a weighted average
of embeddings from recently read articles, with exponential time decay.

Stage 1 retrieval path — produces ~500 candidates in <50ms.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from cache.l4_persistent import FAISSIndex
from data.schema import Candidate, CandidateSource

logger = logging.getLogger(__name__)


class ANNRetriever:
    """FAISS-based nearest neighbor retrieval.

    Retrieves articles similar to the user's interest embedding.
    The user embedding is computed as a time-decay weighted average
    of article embeddings from the user's history.

    Args:
        faiss_index: Pre-built FAISS index.
        default_k: Default number of candidates to retrieve.
        nprobe: Number of IVF cells to search (recall vs. speed).
        time_decay_lambda: Decay rate for user history weighting.
    """

    def __init__(
        self,
        faiss_index: Optional[FAISSIndex] = None,
        default_k: int = 500,
        nprobe: int = 16,
        time_decay_lambda: float = 0.1,
    ):
        self.index = faiss_index or FAISSIndex()
        self.default_k = default_k
        self.nprobe = nprobe
        self.time_decay_lambda = time_decay_lambda

    def retrieve(
        self,
        user_embedding: np.ndarray,
        k: Optional[int] = None,
        exclude_ids: Optional[set[str]] = None,
    ) -> list[Candidate]:
        """Retrieve top-K candidates by embedding similarity.

        Args:
            user_embedding: User interest vector.
            k: Number of candidates (default: self.default_k).
            exclude_ids: Article IDs to exclude (already seen).

        Returns:
            List of Candidate objects with retrieval scores.
        """
        k = k or self.default_k
        start = time.perf_counter()

        # Fetch extra to account for exclusions
        fetch_k = k + len(exclude_ids or [])
        results = self.index.search(
            user_embedding, k=fetch_k, nprobe=self.nprobe
        )

        candidates = []
        for article_id, score in results:
            if exclude_ids and article_id in exclude_ids:
                continue
            candidates.append(
                Candidate(
                    article_id=article_id,
                    source=CandidateSource.ANN,
                    retrieval_score=score,
                )
            )
            if len(candidates) >= k:
                break

        latency_ms = (time.perf_counter() - start) * 1000
        logger.debug(
            f"ANN retrieval: {len(candidates)} candidates in {latency_ms:.1f}ms"
        )
        return candidates

    def compute_user_embedding(
        self,
        article_embeddings: list[np.ndarray],
        timestamps: Optional[list[float]] = None,
        reference_time: Optional[float] = None,
    ) -> np.ndarray:
        """Compute user interest embedding from article history.

        Uses exponential time decay: recent articles have more influence.
        user_vec = Σ (w_i * article_vec_i) where w_i = exp(-λ * hours_since)

        Args:
            article_embeddings: Embeddings of articles the user read.
            timestamps: Timestamps of each interaction (seconds).
            reference_time: Current time (defaults to max timestamp).

        Returns:
            Normalized user embedding vector.
        """
        if not article_embeddings:
            raise ValueError("No article embeddings to compute user vector")

        vectors = np.array(article_embeddings, dtype=np.float32)

        if timestamps and len(timestamps) == len(article_embeddings):
            ref = reference_time or max(timestamps)
            hours_since = np.array(
                [(ref - t) / 3600.0 for t in timestamps], dtype=np.float32
            )
            weights = np.exp(-self.time_decay_lambda * hours_since)
        else:
            # No timestamps — use position-based decay
            n = len(article_embeddings)
            weights = np.exp(-self.time_decay_lambda * np.arange(n, dtype=np.float32))

        # Weighted average
        weights = weights / weights.sum()
        user_vec = np.average(vectors, axis=0, weights=weights)

        # Normalize
        norm = np.linalg.norm(user_vec)
        if norm > 0:
            user_vec = user_vec / norm

        return user_vec.astype(np.float32)

    @property
    def stats(self) -> dict:
        return {
            "retriever": "ann",
            "default_k": self.default_k,
            "nprobe": self.nprobe,
            "index_size": self.index.size,
        }
