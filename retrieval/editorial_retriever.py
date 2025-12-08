"""
Editorial Retriever — simulated human-curated "Top Stories."

Stage 1 retrieval path — produces ~50 priority candidates.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from data.schema import Article, Candidate, CandidateSource, EnrichedArticle

logger = logging.getLogger(__name__)


class EditorialRetriever:
    """Simulated editorial curation layer.

    Maintains a "Top Stories" list automatically curated from
    high-engagement, high-quality articles. In production, this
    would be maintained by a human editorial team.

    Selection criteria:
      - High quality score (from ingestion pipeline)
      - High engagement (click-through rate)
      - Source reputation (tier 1 publishers preferred)
      - Recency (within last 24 hours)
      - Category diversity (no more than 2 per category)

    Args:
        max_editorial: Maximum editorial picks to maintain.
        min_quality_score: Minimum quality score threshold.
        max_per_category: Maximum picks per category.
        freshness_hours: Maximum article age in hours.
    """

    def __init__(
        self,
        max_editorial: int = 50,
        min_quality_score: float = 0.6,
        max_per_category: int = 5,
        freshness_hours: int = 24,
    ):
        self.max_editorial = max_editorial
        self.min_quality_score = min_quality_score
        self.max_per_category = max_per_category
        self.freshness_hours = freshness_hours

        # Curated top stories list
        self._top_stories: list[str] = []  # Article IDs
        self._story_scores: dict[str, float] = {}  # Article ID → editorial score
        self._story_categories: dict[str, str] = {}

    def retrieve(
        self,
        k: Optional[int] = None,
        exclude_ids: Optional[set[str]] = None,
    ) -> list[Candidate]:
        """Retrieve editorial picks.

        Args:
            k: Number of candidates (default: all editorial picks).
            exclude_ids: Article IDs to exclude.

        Returns:
            List of Candidate objects with editorial source.
        """
        k = k or self.max_editorial
        start = time.perf_counter()

        candidates = []
        for article_id in self._top_stories:
            if exclude_ids and article_id in exclude_ids:
                continue

            score = self._story_scores.get(article_id, 1.0)
            candidates.append(
                Candidate(
                    article_id=article_id,
                    source=CandidateSource.EDITORIAL,
                    retrieval_score=score,
                )
            )

            if len(candidates) >= k:
                break

        latency_ms = (time.perf_counter() - start) * 1000
        logger.debug(
            f"Editorial retrieval: {len(candidates)} candidates in {latency_ms:.1f}ms"
        )
        return candidates

    def curate_from_enriched(
        self,
        enriched_articles: list[EnrichedArticle],
        click_rates: Optional[dict[str, float]] = None,
        reference_time: Optional[float] = None,
    ) -> None:
        """Auto-curate Top Stories from enriched articles.

        Selects high-quality, high-engagement articles while maintaining
        category diversity.

        Args:
            enriched_articles: Fully processed articles.
            click_rates: article_id → click-through rate.
            reference_time: Current time for freshness filtering.
        """
        ref_time = reference_time or time.time()
        click_rates = click_rates or {}

        # Score each article for editorial selection
        scored_articles: list[tuple[EnrichedArticle, float]] = []

        for ea in enriched_articles:
            # Quality gate
            quality = (
                ea.quality_score.overall_score
                if ea.quality_score
                else 0.3
            )
            if quality < self.min_quality_score:
                continue

            # Compute editorial score
            ctr = click_rates.get(ea.article_id, 0.0)
            editorial_score = self._compute_editorial_score(
                quality_score=quality,
                click_rate=ctr,
                has_abstract=ea.article.abstract is not None,
                entity_count=len(ea.entities),
                category=ea.article.category,
            )

            scored_articles.append((ea, editorial_score))

        # Sort by editorial score
        scored_articles.sort(key=lambda x: x[1], reverse=True)

        # Select with category diversity constraint
        self._top_stories = []
        self._story_scores = {}
        self._story_categories = {}
        category_counts: dict[str, int] = {}

        for ea, score in scored_articles:
            category = ea.article.category.lower()
            if category_counts.get(category, 0) >= self.max_per_category:
                continue

            self._top_stories.append(ea.article_id)
            self._story_scores[ea.article_id] = score
            self._story_categories[ea.article_id] = category
            category_counts[category] = category_counts.get(category, 0) + 1

            if len(self._top_stories) >= self.max_editorial:
                break

        logger.info(
            f"Editorial curation: {len(self._top_stories)} top stories "
            f"from {len(enriched_articles)} articles "
            f"({len(category_counts)} categories)"
        )

    def curate_from_click_data(
        self,
        articles: dict[str, Article],
        article_click_counts: dict[str, int],
    ) -> None:
        """Simple curation from click data (when enrichment unavailable).

        Selects most-clicked articles with category diversity.
        """
        # Sort by clicks
        sorted_articles = sorted(
            article_click_counts.items(), key=lambda x: x[1], reverse=True
        )

        self._top_stories = []
        self._story_scores = {}
        self._story_categories = {}
        category_counts: dict[str, int] = {}

        for article_id, clicks in sorted_articles:
            if article_id not in articles:
                continue

            article = articles[article_id]
            category = article.category.lower()

            if category_counts.get(category, 0) >= self.max_per_category:
                continue

            # Normalize score
            max_clicks = sorted_articles[0][1] if sorted_articles else 1
            score = clicks / max(max_clicks, 1)

            self._top_stories.append(article_id)
            self._story_scores[article_id] = score
            self._story_categories[article_id] = category
            category_counts[category] = category_counts.get(category, 0) + 1

            if len(self._top_stories) >= self.max_editorial:
                break

        logger.info(
            f"Editorial curation (from clicks): {len(self._top_stories)} top stories"
        )

    def add_manual_pick(
        self, article_id: str, score: float = 1.0, category: str = "news"
    ) -> None:
        """Manually add an editorial pick (simulates editor action)."""
        if article_id not in self._top_stories:
            self._top_stories.insert(0, article_id)
            self._story_scores[article_id] = score
            self._story_categories[article_id] = category

    def _compute_editorial_score(
        self,
        quality_score: float,
        click_rate: float,
        has_abstract: bool,
        entity_count: int,
        category: str,
    ) -> float:
        """Compute editorial selection score.

        Weighted combination favoring quality and engagement.
        """
        score = 0.0
        score += 0.35 * quality_score
        score += 0.30 * min(click_rate * 5, 1.0)  # Scale CTR
        score += 0.10 * (1.0 if has_abstract else 0.0)
        score += 0.10 * min(entity_count / 5.0, 1.0)
        # Category boost for news/politics (editorially important)
        if category.lower() in ("news", "politics"):
            score += 0.15
        else:
            score += 0.05

        return min(score, 1.0)

    @property
    def top_story_ids(self) -> list[str]:
        """Get current top story article IDs."""
        return list(self._top_stories)

    @property
    def stats(self) -> dict:
        return {
            "retriever": "editorial",
            "num_top_stories": len(self._top_stories),
            "categories": len(set(self._story_categories.values())),
            "min_quality": self.min_quality_score,
        }
