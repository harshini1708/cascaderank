"""
Zero-shot topic classification.

Uses facebook/bart-large-mnli for zero-shot classification of articles into
MIND's category taxonomy. Supports multi-label output with independent
confidence scores per topic.

Key design decisions:
  - Multi-label mode so a finance article about a tech company can be tagged
    as both 'finance' and 'technology'.
  - Confidence threshold (default 0.3) filters low-signal topics.
  - Batch processing amortizes model call overhead across articles.
  - Results are cached aggressively — topics don't change after ingestion.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from data.schema import Article, TopicScores

logger = logging.getLogger(__name__)

# Default MIND-aligned topic taxonomy
DEFAULT_TOPICS = [
    "news",
    "sports",
    "finance",
    "entertainment",
    "technology",
    "lifestyle",
    "health",
    "politics",
    "opinion",
    "science",
]


class TopicClassifier:
    """Zero-shot topic classification using NLI-based models.

    Lazy-loads the classification pipeline on first use. Supports both
    single and multi-label classification.

    Args:
        model_name: HuggingFace model identifier.
        candidate_labels: List of topic labels to classify into.
        confidence_threshold: Minimum score to keep a topic.
        multi_label: Allow multiple topics per article.
        device: 'cpu', 'cuda', or 'mps'.
    """

    def __init__(
        self,
        model_name: str = "facebook/bart-large-mnli",
        candidate_labels: Optional[list[str]] = None,
        confidence_threshold: float = 0.3,
        multi_label: bool = True,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.candidate_labels = candidate_labels or DEFAULT_TOPICS
        self.confidence_threshold = confidence_threshold
        self.multi_label = multi_label
        self.device = device
        self._pipeline = None
        self._load_time_ms: float = 0
        self._total_classified: int = 0
        self._total_latency_ms: float = 0

    def _ensure_loaded(self) -> None:
        """Lazy-load the zero-shot classification pipeline."""
        if self._pipeline is not None:
            return

        logger.info(f"Loading topic classifier: {self.model_name}")
        start = time.perf_counter()

        from transformers import pipeline

        self._pipeline = pipeline(
            "zero-shot-classification",
            model=self.model_name,
            device=self.device if self.device != "cpu" else -1,
        )

        self._load_time_ms = (time.perf_counter() - start) * 1000
        logger.info(f"Topic classifier loaded in {self._load_time_ms:.0f}ms")

    def classify(self, text: str, article_id: str = "") -> TopicScores:
        """Classify a single text into topics.

        Args:
            text: Article text (typically title + abstract).
            article_id: Article identifier for the result object.

        Returns:
            TopicScores with confidence per topic (above threshold only).
        """
        self._ensure_loaded()
        assert self._pipeline is not None

        if not text or not text.strip():
            return TopicScores(
                article_id=article_id,
                scores={},
                model_name=self.model_name,
                threshold_applied=self.confidence_threshold,
            )

        start = time.perf_counter()

        result = self._pipeline(
            text,
            candidate_labels=self.candidate_labels,
            multi_label=self.multi_label,
        )

        latency_ms = (time.perf_counter() - start) * 1000
        self._total_classified += 1
        self._total_latency_ms += latency_ms

        # Build scores dict, filtering by threshold
        scores: dict[str, float] = {}
        for label, score in zip(result["labels"], result["scores"]):
            if score >= self.confidence_threshold:
                scores[label] = round(float(score), 4)

        logger.debug(
            f"Classified article {article_id}: "
            f"{len(scores)} topics above threshold in {latency_ms:.0f}ms"
        )

        return TopicScores(
            article_id=article_id,
            scores=scores,
            model_name=self.model_name,
            threshold_applied=self.confidence_threshold,
        )

    def classify_article(self, article: Article) -> TopicScores:
        """Classify an Article object.

        Uses the full_text (title + abstract) for classification,
        which gives better results than title alone.
        """
        return self.classify(article.full_text, article_id=article.article_id)

    def classify_batch(
        self,
        articles: list[Article],
        batch_size: int = 8,
    ) -> list[TopicScores]:
        """Classify multiple articles in batches.

        Note: The zero-shot pipeline doesn't support true batching
        efficiently, so we process sequentially but amortize the
        model loading cost.

        Args:
            articles: List of articles to classify.
            batch_size: Not used for actual batching (zero-shot limitation)
                        but kept for API consistency.

        Returns:
            List of TopicScores, one per article (same order).
        """
        self._ensure_loaded()

        if not articles:
            return []

        start = time.perf_counter()
        results: list[TopicScores] = []

        for article in articles:
            result = self.classify_article(article)
            results.append(result)

        total_ms = (time.perf_counter() - start) * 1000
        avg_topics = (
            sum(len(r.scores) for r in results) / len(results) if results else 0
        )
        logger.info(
            f"Batch classified {len(articles)} articles in {total_ms:.0f}ms "
            f"({total_ms / len(articles):.0f}ms/article, "
            f"avg {avg_topics:.1f} topics/article)"
        )

        return results

    def get_topic_distribution(
        self, topic_scores_list: list[TopicScores]
    ) -> dict[str, float]:
        """Compute aggregate topic distribution across a set of articles.

        Useful for understanding corpus composition and building
        population-level priors for cold-start.

        Returns:
            Topic → average score across all articles.
        """
        if not topic_scores_list:
            return {}

        topic_totals: dict[str, float] = {}
        topic_counts: dict[str, int] = {}

        for ts in topic_scores_list:
            for topic, score in ts.scores.items():
                topic_totals[topic] = topic_totals.get(topic, 0.0) + score
                topic_counts[topic] = topic_counts.get(topic, 0) + 1

        return {
            topic: round(total / topic_counts[topic], 4)
            for topic, total in sorted(
                topic_totals.items(), key=lambda x: x[1], reverse=True
            )
        }

    @property
    def stats(self) -> dict:
        """Return classifier statistics."""
        return {
            "model_name": self.model_name,
            "candidate_labels": self.candidate_labels,
            "confidence_threshold": self.confidence_threshold,
            "multi_label": self.multi_label,
            "device": self.device,
            "load_time_ms": self._load_time_ms,
            "is_loaded": self._pipeline is not None,
            "total_classified": self._total_classified,
            "avg_latency_ms": (
                round(self._total_latency_ms / self._total_classified, 1)
                if self._total_classified > 0
                else 0
            ),
        }
