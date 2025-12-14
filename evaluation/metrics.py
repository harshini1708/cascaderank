"""
Evaluation Metrics — multi-dimensional recommendation quality.

Computes standard IR metrics (nDCG, MRR, HitRate) plus recommendation-
specific metrics (diversity, freshness, coverage, privacy-utility tradeoff).

Key design: separate metric functions are composable and can be used
independently for ablation studies.

All metrics operate on the MIND-style evaluation format:
  - impressions: list of (article_id, was_clicked) pairs per session
  - predictions: ranked list of article_ids
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def ndcg_at_k(
    y_true: list[int],
    y_pred_scores: list[float],
    k: int = 10,
) -> float:
    """Normalized Discounted Cumulative Gain @ k.

    Uses the standard nDCG formula with binary relevance.

    Args:
        y_true: Binary relevance labels (1 = clicked, 0 = not).
        y_pred_scores: Predicted scores (higher = more relevant).
        k: Cutoff position.

    Returns:
        nDCG@k in [0, 1].
    """
    if not y_true or not y_pred_scores:
        return 0.0

    # Sort by predicted scores descending
    order = np.argsort(y_pred_scores)[::-1]
    y_true_sorted = np.array(y_true)[order]

    # DCG@k
    dcg = 0.0
    for i in range(min(k, len(y_true_sorted))):
        dcg += y_true_sorted[i] / math.log2(i + 2)

    # Ideal DCG@k
    ideal_sorted = sorted(y_true, reverse=True)
    idcg = 0.0
    for i in range(min(k, len(ideal_sorted))):
        idcg += ideal_sorted[i] / math.log2(i + 2)

    if idcg == 0:
        return 0.0

    return dcg / idcg


def mrr(
    y_true: list[int],
    y_pred_scores: list[float],
) -> float:
    """Mean Reciprocal Rank.

    Returns 1/rank of the first relevant item.
    """
    if not y_true or not y_pred_scores:
        return 0.0

    order = np.argsort(y_pred_scores)[::-1]
    y_true_sorted = np.array(y_true)[order]

    for i, rel in enumerate(y_true_sorted):
        if rel > 0:
            return 1.0 / (i + 1)
    return 0.0


def hit_rate_at_k(
    y_true: list[int],
    y_pred_scores: list[float],
    k: int = 10,
) -> float:
    """Hit Rate @ k — whether any relevant item appears in top k.

    Returns 1.0 if at least one relevant item is in top-k, else 0.0.
    """
    if not y_true or not y_pred_scores:
        return 0.0

    order = np.argsort(y_pred_scores)[::-1]
    y_true_sorted = np.array(y_true)[order]

    return 1.0 if any(y_true_sorted[:k] > 0) else 0.0


def precision_at_k(
    y_true: list[int],
    y_pred_scores: list[float],
    k: int = 10,
) -> float:
    """Precision @ k — fraction of top-k that are relevant."""
    if not y_true or not y_pred_scores:
        return 0.0

    order = np.argsort(y_pred_scores)[::-1]
    y_true_sorted = np.array(y_true)[order]

    return float(np.sum(y_true_sorted[:k]) / k)


def auc_score(
    y_true: list[int],
    y_pred_scores: list[float],
) -> float:
    """AUC (Area Under ROC Curve).

    Computed using the trapezoidal rule for efficiency.
    """
    if not y_true or not y_pred_scores or sum(y_true) == 0:
        return 0.5

    # Sort by predicted scores descending
    pairs = sorted(zip(y_pred_scores, y_true), key=lambda x: -x[0])

    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:
        return 0.5

    tp = 0
    fp = 0
    auc = 0.0

    for _, label in pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
            auc += tp  # Add the number of positives ranked above this negative

    return auc / (n_pos * n_neg)


# ── Diversity Metrics ───────────────────────────────────────────


def intra_list_diversity(
    embeddings: list[np.ndarray],
) -> float:
    """Intra-List Diversity (ILD).

    Average pairwise distance between recommended items.
    Higher = more diverse recommendations.

    Args:
        embeddings: Embedding vectors of recommended articles.

    Returns:
        Average pairwise (1 - cosine similarity) in [0, 2].
    """
    if len(embeddings) < 2:
        return 0.0

    total_dist = 0.0
    pairs = 0

    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sim = float(np.dot(embeddings[i], embeddings[j]))
            total_dist += 1.0 - sim
            pairs += 1

    return total_dist / pairs if pairs > 0 else 0.0


def category_entropy(categories: list[str]) -> float:
    """Shannon entropy of category distribution.

    Higher = more diverse topic coverage.
    """
    if not categories:
        return 0.0

    from collections import Counter

    counts = Counter(categories)
    total = len(categories)
    probs = [c / total for c in counts.values()]

    return -sum(p * math.log2(p) for p in probs if p > 0)


def source_diversity(publishers: list[str]) -> float:
    """Fraction of unique publishers in the recommendation list.

    1.0 = every article from a different publisher.
    """
    if not publishers:
        return 0.0
    return len(set(publishers)) / len(publishers)


def coverage(
    recommended_ids: set[str],
    total_article_ids: set[str],
) -> float:
    """Catalog coverage — fraction of total catalog recommended.

    Tracks whether the system is stuck in a "popular item" bubble.
    """
    if not total_article_ids:
        return 0.0
    return len(recommended_ids & total_article_ids) / len(total_article_ids)


# ── Freshness Metrics ───────────────────────────────────────────


def freshness_score(
    article_ages_hours: list[float],
    freshness_hours: float = 24.0,
) -> float:
    """Fraction of recommended articles that are 'fresh'.

    Args:
        article_ages_hours: Age of each recommended article in hours.
        freshness_hours: Threshold for 'fresh' (default: 24h).

    Returns:
        Fraction of articles below the freshness threshold.
    """
    if not article_ages_hours:
        return 0.0
    fresh_count = sum(1 for age in article_ages_hours if age < freshness_hours)
    return fresh_count / len(article_ages_hours)


def mean_article_age(article_ages_hours: list[float]) -> float:
    """Mean age of recommended articles in hours."""
    if not article_ages_hours:
        return 0.0
    return sum(article_ages_hours) / len(article_ages_hours)


# ── Privacy-Utility Metrics ─────────────────────────────────────


def privacy_utility_tradeoff(
    ndcg_with_dp: float,
    ndcg_without_dp: float,
) -> dict[str, float]:
    """Measure the cost of privacy (DP) on recommendation quality.

    Returns:
        Dict with utility retention and cost metrics.
    """
    if ndcg_without_dp == 0:
        return {"utility_retention": 0.0, "privacy_cost": 1.0}

    retention = ndcg_with_dp / ndcg_without_dp
    cost = 1.0 - retention

    return {
        "ndcg_with_dp": round(ndcg_with_dp, 4),
        "ndcg_without_dp": round(ndcg_without_dp, 4),
        "utility_retention": round(retention, 4),
        "privacy_cost": round(cost, 4),
    }


# ── Aggregate Metrics ───────────────────────────────────────────


class MetricsAggregator:
    """Collect and aggregate metrics across multiple evaluation sessions.

    Computes mean, std, and per-session breakdowns for all metrics.
    """

    def __init__(self) -> None:
        self._session_metrics: list[dict[str, float]] = []

    def add_session(
        self,
        y_true: list[int],
        y_pred_scores: list[float],
        article_embeddings: Optional[list[np.ndarray]] = None,
        article_categories: Optional[list[str]] = None,
        article_publishers: Optional[list[str]] = None,
        article_ages_hours: Optional[list[float]] = None,
    ) -> dict[str, float]:
        """Compute all metrics for one session and record them.

        Args:
            y_true: Binary labels (in impression order).
            y_pred_scores: Predicted scores (same order).
            article_embeddings: Embeddings (for diversity metrics).
            article_categories: Categories (for topic diversity).
            article_publishers: Publishers (for source diversity).
            article_ages_hours: Article ages (for freshness).

        Returns:
            Dict of all metrics for this session.
        """
        metrics: dict[str, float] = {
            "ndcg@5": ndcg_at_k(y_true, y_pred_scores, k=5),
            "ndcg@10": ndcg_at_k(y_true, y_pred_scores, k=10),
            "mrr": mrr(y_true, y_pred_scores),
            "hit_rate@5": hit_rate_at_k(y_true, y_pred_scores, k=5),
            "hit_rate@10": hit_rate_at_k(y_true, y_pred_scores, k=10),
            "precision@5": precision_at_k(y_true, y_pred_scores, k=5),
            "auc": auc_score(y_true, y_pred_scores),
        }

        if article_embeddings and len(article_embeddings) >= 2:
            # Get top-10 recommended embeddings
            order = np.argsort(y_pred_scores)[::-1][:10]
            top_embs = [article_embeddings[i] for i in order if i < len(article_embeddings)]
            metrics["ild@10"] = intra_list_diversity(top_embs)

        if article_categories:
            order = np.argsort(y_pred_scores)[::-1][:10]
            top_cats = [article_categories[i] for i in order if i < len(article_categories)]
            metrics["category_entropy@10"] = category_entropy(top_cats)

        if article_publishers:
            order = np.argsort(y_pred_scores)[::-1][:10]
            top_pubs = [article_publishers[i] for i in order if i < len(article_publishers)]
            metrics["source_diversity@10"] = source_diversity(top_pubs)

        if article_ages_hours:
            order = np.argsort(y_pred_scores)[::-1][:10]
            top_ages = [article_ages_hours[i] for i in order if i < len(article_ages_hours)]
            metrics["freshness@10"] = freshness_score(top_ages)
            metrics["mean_age_hours@10"] = mean_article_age(top_ages)

        self._session_metrics.append(metrics)
        return metrics

    def aggregate(self) -> dict[str, dict[str, float]]:
        """Aggregate metrics across all sessions.

        Returns:
            Metric name → {mean, std, min, max, count}.
        """
        if not self._session_metrics:
            return {}

        all_keys = set()
        for m in self._session_metrics:
            all_keys.update(m.keys())

        result: dict[str, dict[str, float]] = {}
        for key in sorted(all_keys):
            values = [m.get(key, 0.0) for m in self._session_metrics if key in m]
            if values:
                result[key] = {
                    "mean": round(float(np.mean(values)), 4),
                    "std": round(float(np.std(values)), 4),
                    "min": round(float(np.min(values)), 4),
                    "max": round(float(np.max(values)), 4),
                    "count": len(values),
                }

        return result

    @property
    def num_sessions(self) -> int:
        return len(self._session_metrics)

    def reset(self) -> None:
        self._session_metrics.clear()
