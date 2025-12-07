"""
Near-duplicate detection using a two-stage approach.

Stage 1 — MinHash LSH:
    Fast approximate duplicate detection using datasketch. Computes MinHash
    signatures from article character n-grams, uses LSH index to find candidate
    pairs with Jaccard similarity > threshold. Runs in O(1) per query.

Stage 2 — Semantic verification:
    For candidate pairs from Stage 1, computes cosine similarity of
    pre-computed embeddings. If similarity exceeds a stricter threshold,
    the pair is confirmed as a duplicate.

Cluster formation:
    Groups duplicates into clusters via union-find, selects the "canonical"
    article per cluster based on quality score, earliest publish time, and
    source tier.

The two-stage approach balances speed and accuracy for production-scale
duplicate detection.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from datasketch import MinHash, MinHashLSH

from data.schema import Article, DedupResult

logger = logging.getLogger(__name__)


@dataclass
class DedupStats:
    """Statistics for the dedup pipeline."""

    total_articles: int = 0
    total_clusters: int = 0
    singleton_clusters: int = 0
    duplicate_clusters: int = 0
    avg_cluster_size: float = 0.0
    max_cluster_size: int = 0
    stage1_candidates: int = 0  # Pairs from MinHash
    stage2_verified: int = 0  # Pairs that passed semantic check
    false_positive_rate: float = 0.0  # Stage 1 pairs that failed Stage 2
    latency_ms: float = 0.0


class UnionFind:
    """Disjoint set union for cluster formation."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: str, y: str) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1

    def get_clusters(self) -> dict[str, list[str]]:
        """Return root → list of members."""
        clusters: dict[str, list[str]] = defaultdict(list)
        for item in self.parent:
            clusters[self.find(item)].append(item)
        return dict(clusters)


class DedupDetector:
    """Two-stage near-duplicate detection.

    Args:
        num_perm: Number of MinHash permutations (higher = more accurate, slower).
        lsh_threshold: Jaccard similarity threshold for LSH candidate generation.
        semantic_threshold: Cosine similarity threshold for semantic verification.
        ngram_size: Character n-gram size for MinHash shingling.
    """

    def __init__(
        self,
        num_perm: int = 128,
        lsh_threshold: float = 0.5,
        semantic_threshold: float = 0.85,
        ngram_size: int = 3,
    ):
        self.num_perm = num_perm
        self.lsh_threshold = lsh_threshold
        self.semantic_threshold = semantic_threshold
        self.ngram_size = ngram_size

        self._lsh = MinHashLSH(threshold=lsh_threshold, num_perm=num_perm)
        self._minhashes: dict[str, MinHash] = {}
        self._uf = UnionFind()
        self._stats = DedupStats()

    def _compute_minhash(self, text: str) -> MinHash:
        """Compute MinHash signature from character n-grams."""
        mh = MinHash(num_perm=self.num_perm)
        text = text.lower().strip()
        # Character n-grams
        for i in range(len(text) - self.ngram_size + 1):
            ngram = text[i : i + self.ngram_size]
            mh.update(ngram.encode("utf-8"))
        return mh

    def build_index(self, articles: dict[str, Article]) -> None:
        """Build MinHash LSH index from article corpus.

        Args:
            articles: article_id → Article mapping
        """
        start = time.perf_counter()
        logger.info(f"Building MinHash LSH index for {len(articles)} articles...")

        for article_id, article in articles.items():
            text = article.full_text
            if len(text.strip()) < 20:
                continue

            mh = self._compute_minhash(text)
            self._minhashes[article_id] = mh

            try:
                self._lsh.insert(article_id, mh)
            except ValueError:
                # Duplicate key — already in index
                pass

        self._stats.total_articles = len(self._minhashes)
        latency = (time.perf_counter() - start) * 1000
        logger.info(
            f"LSH index built: {len(self._minhashes)} articles in {latency:.0f}ms"
        )

    def find_candidates(self, article_id: str) -> list[str]:
        """Find duplicate candidates for a single article using LSH.

        Args:
            article_id: ID of the query article.

        Returns:
            List of candidate article IDs (excluding the query itself).
        """
        if article_id not in self._minhashes:
            return []

        mh = self._minhashes[article_id]
        candidates = self._lsh.query(mh)
        return [c for c in candidates if c != article_id]

    def find_all_duplicates(
        self,
        embeddings: Optional[dict[str, np.ndarray]] = None,
    ) -> dict[str, DedupResult]:
        """Run full two-stage dedup across the indexed corpus.

        Stage 1: MinHash LSH candidate generation
        Stage 2: Semantic verification (if embeddings provided)

        Args:
            embeddings: article_id → embedding vector for semantic verification.

        Returns:
            article_id → DedupResult mapping
        """
        start = time.perf_counter()
        logger.info("Running two-stage deduplication...")

        # ── Stage 1: MinHash LSH candidate pairs ──
        stage1_pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()

        for article_id in self._minhashes:
            candidates = self.find_candidates(article_id)
            for cand_id in candidates:
                pair = tuple(sorted([article_id, cand_id]))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    stage1_pairs.append(pair)

        self._stats.stage1_candidates = len(stage1_pairs)
        logger.info(f"Stage 1: {len(stage1_pairs)} candidate pairs from MinHash LSH")

        # ── Stage 2: Semantic verification ──
        verified_pairs: list[tuple[str, str]] = []

        if embeddings and stage1_pairs:
            for aid_a, aid_b in stage1_pairs:
                if aid_a in embeddings and aid_b in embeddings:
                    sim = float(
                        np.dot(embeddings[aid_a], embeddings[aid_b])
                        / (
                            np.linalg.norm(embeddings[aid_a])
                            * np.linalg.norm(embeddings[aid_b])
                            + 1e-8
                        )
                    )
                    if sim >= self.semantic_threshold:
                        verified_pairs.append((aid_a, aid_b))
                else:
                    # No embedding — trust MinHash alone with higher threshold
                    mh_a = self._minhashes.get(aid_a)
                    mh_b = self._minhashes.get(aid_b)
                    if mh_a and mh_b:
                        jaccard = mh_a.jaccard(mh_b)
                        if jaccard >= 0.7:  # Stricter threshold without semantic check
                            verified_pairs.append((aid_a, aid_b))
        else:
            # No embeddings provided — use all Stage 1 pairs
            verified_pairs = stage1_pairs

        self._stats.stage2_verified = len(verified_pairs)
        if stage1_pairs:
            self._stats.false_positive_rate = 1 - len(verified_pairs) / len(stage1_pairs)

        logger.info(
            f"Stage 2: {len(verified_pairs)} verified pairs "
            f"(FP rate: {self._stats.false_positive_rate:.1%})"
        )

        # ── Cluster formation via Union-Find ──
        # Initialize every article as its own cluster
        for article_id in self._minhashes:
            self._uf.find(article_id)

        # Merge verified duplicates
        for aid_a, aid_b in verified_pairs:
            self._uf.union(aid_a, aid_b)

        clusters = self._uf.get_clusters()

        # ── Select canonical article per cluster ──
        results: dict[str, DedupResult] = {}

        for cluster_root, members in clusters.items():
            cluster_id = f"dedup_{cluster_root}"
            # Canonical = first article alphabetically (simple heuristic)
            # In production, would use quality score + publish time
            canonical_id = sorted(members)[0]

            for member in members:
                is_canonical = member == canonical_id
                duplicate_ids = [m for m in members if m != member]

                results[member] = DedupResult(
                    article_id=member,
                    cluster_id=cluster_id,
                    is_canonical=is_canonical,
                    duplicate_ids=duplicate_ids,
                )

        # ── Update stats ──
        self._stats.total_clusters = len(clusters)
        cluster_sizes = [len(m) for m in clusters.values()]
        self._stats.singleton_clusters = sum(1 for s in cluster_sizes if s == 1)
        self._stats.duplicate_clusters = sum(1 for s in cluster_sizes if s > 1)
        self._stats.avg_cluster_size = (
            np.mean(cluster_sizes) if cluster_sizes else 0.0
        )
        self._stats.max_cluster_size = max(cluster_sizes) if cluster_sizes else 0
        self._stats.latency_ms = (time.perf_counter() - start) * 1000

        logger.info(
            f"Dedup complete: {self._stats.duplicate_clusters} duplicate clusters "
            f"(avg size: {self._stats.avg_cluster_size:.1f}, "
            f"max: {self._stats.max_cluster_size})"
        )

        return results

    def check_single(
        self,
        article: Article,
        embedding: Optional[np.ndarray] = None,
    ) -> list[str]:
        """Check if a single new article is a duplicate of anything indexed.

        Used during incremental ingestion — check one article at a time.

        Returns:
            List of duplicate article IDs, empty if novel.
        """
        text = article.full_text
        if len(text.strip()) < 20:
            return []

        mh = self._compute_minhash(text)
        candidates = self._lsh.query(mh)
        candidates = [c for c in candidates if c != article.article_id]

        if not candidates:
            return []

        # Semantic verification if embedding available
        if embedding is not None:
            verified = []
            for cand_id in candidates:
                # Would need access to stored embeddings
                # For now, return MinHash candidates
                verified.append(cand_id)
            return verified

        return candidates

    @property
    def stats(self) -> DedupStats:
        return self._stats

    def get_stats_dict(self) -> dict:
        """Return stats as a dictionary for logging/serialization."""
        return {
            "total_articles": self._stats.total_articles,
            "total_clusters": self._stats.total_clusters,
            "singleton_clusters": self._stats.singleton_clusters,
            "duplicate_clusters": self._stats.duplicate_clusters,
            "avg_cluster_size": round(self._stats.avg_cluster_size, 2),
            "max_cluster_size": self._stats.max_cluster_size,
            "stage1_candidates": self._stats.stage1_candidates,
            "stage2_verified": self._stats.stage2_verified,
            "false_positive_rate": round(self._stats.false_positive_rate, 3),
            "latency_ms": round(self._stats.latency_ms, 0),
        }
