"""
MIND dataset loader.

Parses MIND TSV files (news.tsv, behaviors.tsv) into typed Pydantic schema
objects. Handles the quirks of the MIND format: tab-separated fields, JSON
entity columns, space-separated history, and '-' separated impression labels.

Key functions:
    load_articles(path) → list[Article]
    load_behaviors(path) → list[BehaviorRecord]
    load_interactions(path) → list[Interaction]
    load_dataset(data_dir, split) → MINDDataset
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from data.schema import (
    Article,
    BehaviorRecord,
    Impression,
    Interaction,
    InteractionType,
)

logger = logging.getLogger(__name__)


@dataclass
class MINDDataset:
    """Container for a loaded MIND split."""

    split: str
    articles: dict[str, Article]  # article_id → Article
    behaviors: list[BehaviorRecord]
    interactions: list[Interaction]

    @property
    def num_articles(self) -> int:
        return len(self.articles)

    @property
    def num_behaviors(self) -> int:
        return len(self.behaviors)

    @property
    def num_interactions(self) -> int:
        return len(self.interactions)

    @property
    def num_users(self) -> int:
        return len({b.user_id for b in self.behaviors})

    def summary(self) -> str:
        """Return a human-readable summary of the dataset."""
        lines = [
            f"MIND Dataset — {self.split}",
            f"  Articles:     {self.num_articles:,}",
            f"  Behaviors:    {self.num_behaviors:,}",
            f"  Interactions: {self.num_interactions:,}",
            f"  Users:        {self.num_users:,}",
        ]
        if self.interactions:
            clicks = sum(1 for i in self.interactions if i.interaction_type == InteractionType.CLICK)
            ctr = clicks / len(self.interactions) * 100 if self.interactions else 0
            lines.append(f"  Click-Through Rate: {ctr:.1f}%")
        return "\n".join(lines)


def parse_mind_datetime(dt_str: str) -> Optional[datetime]:
    """Parse MIND timestamp format: '11/15/2019 7:01:46 AM'."""
    if not dt_str or dt_str.strip() == "":
        return None
    try:
        return datetime.strptime(dt_str.strip(), "%m/%d/%Y %I:%M:%S %p")
    except ValueError:
        try:
            return datetime.strptime(dt_str.strip(), "%m/%d/%Y %H:%M:%S")
        except ValueError:
            logger.warning(f"Could not parse datetime: '{dt_str}'")
            return None


def load_articles(
    news_tsv_path: Path,
    show_progress: bool = True,
) -> dict[str, Article]:
    """Parse MIND news.tsv into Article objects.

    MIND news.tsv columns (tab-separated):
        0: News ID
        1: Category
        2: Subcategory
        3: Title
        4: Abstract
        5: URL
        6: Title Entities (JSON)
        7: Abstract Entities (JSON)
    """
    articles: dict[str, Article] = {}
    path = Path(news_tsv_path)

    if not path.exists():
        raise FileNotFoundError(f"News file not found: {path}")

    total_lines = sum(1 for _ in open(path, "r", encoding="utf-8"))
    logger.info(f"Loading {total_lines:,} articles from {path}")

    with open(path, "r", encoding="utf-8") as f:
        iterator = tqdm(f, total=total_lines, desc="Loading articles") if show_progress else f

        for line in iterator:
            parts = line.strip().split("\t")
            if len(parts) < 5:
                logger.warning(f"Skipping malformed line (only {len(parts)} fields)")
                continue

            article_id = parts[0]
            category = parts[1] if len(parts) > 1 else "unknown"
            subcategory = parts[2] if len(parts) > 2 else None
            title = parts[3] if len(parts) > 3 else ""
            abstract = parts[4] if len(parts) > 4 and parts[4] else None
            url = parts[5] if len(parts) > 5 else None
            title_entities = parts[6] if len(parts) > 6 and parts[6] else None
            abstract_entities = parts[7] if len(parts) > 7 and parts[7] else None

            if not title.strip():
                logger.warning(f"Skipping article {article_id}: empty title")
                continue

            # Extract publisher from URL if available
            publisher = None
            if url:
                try:
                    from urllib.parse import urlparse
                    parsed = urlparse(url)
                    publisher = parsed.netloc.replace("www.", "")
                except Exception:
                    pass

            articles[article_id] = Article(
                article_id=article_id,
                title=title,
                abstract=abstract,
                category=category,
                subcategory=subcategory,
                url=url,
                title_entities=title_entities,
                abstract_entities=abstract_entities,
                publisher=publisher,
            )

    logger.info(f"Loaded {len(articles):,} articles (skipped {total_lines - len(articles):,})")
    return articles


def load_behaviors(
    behaviors_tsv_path: Path,
    show_progress: bool = True,
) -> list[BehaviorRecord]:
    """Parse MIND behaviors.tsv into BehaviorRecord objects.

    MIND behaviors.tsv columns (tab-separated):
        0: Impression ID
        1: User ID
        2: Time
        3: History (space-separated article IDs)
        4: Impressions (space-separated 'ArticleID-Label' pairs)
    """
    behaviors: list[BehaviorRecord] = []
    path = Path(behaviors_tsv_path)

    if not path.exists():
        raise FileNotFoundError(f"Behaviors file not found: {path}")

    total_lines = sum(1 for _ in open(path, "r", encoding="utf-8"))
    logger.info(f"Loading {total_lines:,} behavior records from {path}")

    with open(path, "r", encoding="utf-8") as f:
        iterator = tqdm(f, total=total_lines, desc="Loading behaviors") if show_progress else f

        for line in iterator:
            parts = line.strip().split("\t")
            if len(parts) < 5:
                logger.warning(f"Skipping malformed behavior line (only {len(parts)} fields)")
                continue

            impression_id = parts[0]
            user_id = parts[1]
            timestamp = parse_mind_datetime(parts[2])
            if timestamp is None:
                timestamp = datetime(2019, 11, 15)  # Default fallback

            # Parse history: space-separated article IDs
            history: list[str] = []
            if parts[3] and parts[3].strip():
                history = parts[3].strip().split()

            # Parse impressions: space-separated "ArticleID-Label" pairs
            impressions: list[Impression] = []
            if parts[4] and parts[4].strip():
                for idx, imp_str in enumerate(parts[4].strip().split()):
                    if "-" in imp_str:
                        aid, label = imp_str.rsplit("-", 1)
                        clicked = label == "1"
                    else:
                        aid = imp_str
                        clicked = False

                    impressions.append(
                        Impression(
                            article_id=aid,
                            clicked=clicked,
                            position=idx,
                        )
                    )

            behaviors.append(
                BehaviorRecord(
                    impression_id=impression_id,
                    user_id=user_id,
                    timestamp=timestamp,
                    history=history,
                    impressions=impressions,
                )
            )

    logger.info(f"Loaded {len(behaviors):,} behavior records")
    return behaviors


def extract_interactions(
    behaviors: list[BehaviorRecord],
) -> list[Interaction]:
    """Extract individual interactions from behavior records.

    Each impression with a click label becomes an Interaction object.
    clicks → InteractionType.CLICK
    non-clicks → InteractionType.SKIP
    """
    interactions: list[Interaction] = []

    for behavior in behaviors:
        for impression in behavior.impressions:
            interaction_type = (
                InteractionType.CLICK if impression.clicked else InteractionType.SKIP
            )
            interactions.append(
                Interaction(
                    user_id=behavior.user_id,
                    article_id=impression.article_id,
                    interaction_type=interaction_type,
                    timestamp=behavior.timestamp,
                    position=impression.position,
                )
            )

    return interactions


def load_dataset(
    data_dir: str | Path,
    split: str = "train",
    show_progress: bool = True,
) -> MINDDataset:
    """Load a complete MIND dataset split.

    Args:
        data_dir: Root directory containing train/ and dev/ subdirectories
        split: 'train' or 'dev'
        show_progress: Show tqdm progress bars

    Returns:
        A MINDDataset with all articles, behaviors, and interactions loaded
    """
    data_path = Path(data_dir) / split
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset split not found: {data_path}. "
            f"Run 'python -m data.download_mind' first."
        )

    logger.info(f"Loading MIND-{split} from {data_path}")

    # Load articles
    articles = load_articles(data_path / "news.tsv", show_progress=show_progress)

    # Load behaviors
    behaviors = load_behaviors(
        data_path / "behaviors.tsv", show_progress=show_progress
    )

    # Extract interactions
    interactions = extract_interactions(behaviors)

    dataset = MINDDataset(
        split=split,
        articles=articles,
        behaviors=behaviors,
        interactions=interactions,
    )

    print(f"\n{dataset.summary()}")
    return dataset
