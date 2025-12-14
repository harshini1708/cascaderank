"""
Chronological data splitter for evaluation.

News recommendation evaluation MUST use chronological splits to avoid
data leakage. Random splitting would let the model "see the future"
since news articles have strong temporal patterns.

Split strategy (MIND-aligned):
  - Sort all behaviors by timestamp
  - Train: first 80% of sessions
  - Validation: next 10%
  - Test: final 10%

Alternative: time-based split (e.g., train on days 1-4, val on day 5,
test on day 6 for the MIND-small dataset which covers 6 weeks).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from data.schema import BehaviorRecord, Interaction

logger = logging.getLogger(__name__)


@dataclass
class DataSplit:
    """Container for a train/val/test split."""

    train_behaviors: list[BehaviorRecord]
    val_behaviors: list[BehaviorRecord]
    test_behaviors: list[BehaviorRecord]

    train_interactions: list[Interaction]
    val_interactions: list[Interaction]
    test_interactions: list[Interaction]

    # Articles available at each split point
    train_article_ids: set[str]
    val_article_ids: set[str]
    test_article_ids: set[str]

    @property
    def summary(self) -> dict:
        return {
            "train": {
                "behaviors": len(self.train_behaviors),
                "interactions": len(self.train_interactions),
                "articles": len(self.train_article_ids),
            },
            "val": {
                "behaviors": len(self.val_behaviors),
                "interactions": len(self.val_interactions),
                "articles": len(self.val_article_ids),
            },
            "test": {
                "behaviors": len(self.test_behaviors),
                "interactions": len(self.test_interactions),
                "articles": len(self.test_article_ids),
            },
        }


class ChronologicalSplitter:
    """Time-aware data splitting for news recommendation evaluation.

    Ensures no temporal leakage: training data is strictly before
    validation, which is strictly before test.

    Args:
        train_ratio: Fraction of data for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for testing (inferred if not specified).
    """

    def __init__(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: Optional[float] = None,
    ):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio or (1.0 - train_ratio - val_ratio)

        assert abs(self.train_ratio + self.val_ratio + self.test_ratio - 1.0) < 1e-6

    def split(
        self,
        behaviors: list[BehaviorRecord],
        interactions: Optional[list[Interaction]] = None,
        article_ids: Optional[set[str]] = None,
    ) -> DataSplit:
        """Split behaviors chronologically.

        Behaviors should already be in chronological order (as in MIND).
        If not, they are sorted by timestamp.

        Args:
            behaviors: All behavior records.
            interactions: Optionally split interactions too.
            article_ids: All available article IDs.

        Returns:
            DataSplit with train/val/test partitions.
        """
        # Sort by timestamp
        sorted_behaviors = sorted(
            behaviors,
            key=lambda b: b.timestamp if b.timestamp else "",
        )

        n = len(sorted_behaviors)
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))

        train_beh = sorted_behaviors[:train_end]
        val_beh = sorted_behaviors[train_end:val_end]
        test_beh = sorted_behaviors[val_end:]

        # Split interactions similarly
        train_inter: list[Interaction] = []
        val_inter: list[Interaction] = []
        test_inter: list[Interaction] = []

        if interactions:
            sorted_inter = sorted(
                interactions,
                key=lambda i: i.timestamp.isoformat() if i.timestamp else "",
            )
            n_inter = len(sorted_inter)
            inter_train_end = int(n_inter * self.train_ratio)
            inter_val_end = int(n_inter * (self.train_ratio + self.val_ratio))

            train_inter = sorted_inter[:inter_train_end]
            val_inter = sorted_inter[inter_train_end:inter_val_end]
            test_inter = sorted_inter[inter_val_end:]

        # Article IDs visible at each split
        all_articles = article_ids or set()

        # Train articles: articles that appear in train behaviors
        train_articles = self._extract_article_ids(train_beh)
        # Val: train articles + articles appearing in val behaviors
        val_articles = train_articles | self._extract_article_ids(val_beh)
        # Test: all articles
        test_articles = val_articles | self._extract_article_ids(test_beh)

        split = DataSplit(
            train_behaviors=train_beh,
            val_behaviors=val_beh,
            test_behaviors=test_beh,
            train_interactions=train_inter,
            val_interactions=val_inter,
            test_interactions=test_inter,
            train_article_ids=train_articles,
            val_article_ids=val_articles,
            test_article_ids=test_articles,
        )

        logger.info(f"Chronological split: {split.summary}")
        return split

    def split_by_time(
        self,
        behaviors: list[BehaviorRecord],
        train_cutoff: str,
        val_cutoff: str,
        interactions: Optional[list[Interaction]] = None,
    ) -> DataSplit:
        """Split by explicit time boundaries.

        Alternative to ratio-based splitting when you want specific
        date boundaries.

        Args:
            behaviors: All behavior records.
            train_cutoff: ISO timestamp — behaviors before this are training.
            val_cutoff: ISO timestamp — behaviors between train_cutoff and
                       this are validation.
            interactions: Optionally split interactions too.

        Returns:
            DataSplit with train/val/test partitions.
        """
        train_beh = []
        val_beh = []
        test_beh = []

        for b in behaviors:
            ts = b.timestamp or ""
            if ts < train_cutoff:
                train_beh.append(b)
            elif ts < val_cutoff:
                val_beh.append(b)
            else:
                test_beh.append(b)

        train_inter: list[Interaction] = []
        val_inter: list[Interaction] = []
        test_inter: list[Interaction] = []

        if interactions:
            for i in interactions:
                ts = i.timestamp.isoformat() if i.timestamp else ""
                if ts < train_cutoff:
                    train_inter.append(i)
                elif ts < val_cutoff:
                    val_inter.append(i)
                else:
                    test_inter.append(i)

        split = DataSplit(
            train_behaviors=train_beh,
            val_behaviors=val_beh,
            test_behaviors=test_beh,
            train_interactions=train_inter,
            val_interactions=val_inter,
            test_interactions=test_inter,
            train_article_ids=self._extract_article_ids(train_beh),
            val_article_ids=(
                self._extract_article_ids(train_beh)
                | self._extract_article_ids(val_beh)
            ),
            test_article_ids=(
                self._extract_article_ids(train_beh)
                | self._extract_article_ids(val_beh)
                | self._extract_article_ids(test_beh)
            ),
        )

        logger.info(
            f"Time-based split: train<{train_cutoff}, "
            f"val<{val_cutoff}, test>={val_cutoff}"
        )
        logger.info(f"Split sizes: {split.summary}")
        return split

    @staticmethod
    def _extract_article_ids(behaviors: list[BehaviorRecord]) -> set[str]:
        """Extract all article IDs mentioned in behaviors."""
        article_ids: set[str] = set()
        for b in behaviors:
            for imp in b.impressions:
                article_ids.add(imp.article_id)
            article_ids.update(b.history)
        return article_ids
