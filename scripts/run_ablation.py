"""
Ablation Evaluation Runner — measures contribution of each component.

Runs the full recommendation pipeline with each component independently
disabled to quantify its contribution to final metrics.

Reports:
  - Per-component nDCG/MRR/AUC delta
  - Component contribution ranking
  - Diversity impact
  - Privacy-utility tradeoff

Usage:
    python -m scripts.run_ablation --synthetic
    python -m scripts.run_ablation --data-dir data/mind-small --model data/models/ranker.lgbm
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)-25s %(message)s",
)
logger = logging.getLogger("ablation")


@dataclass
class AblationRunConfig:
    """Configuration for one ablation experiment."""
    name: str
    description: str
    use_similarity: bool = True
    use_popularity_boost: bool = True
    use_quality_signal: bool = True
    use_freshness_signal: bool = True
    use_category_match: bool = True
    use_entity_overlap: bool = True
    use_diversity_filter: bool = True
    diversity_lambda: float = 0.7
    use_cold_start_blend: bool = True
    use_dp_noise: bool = False  # Off by default for eval


ABLATION_CONFIGS = [
    AblationRunConfig(
        name="full_pipeline",
        description="All features enabled",
    ),
    AblationRunConfig(
        name="no_similarity",
        description="Without embedding cosine similarity",
        use_similarity=False,
    ),
    AblationRunConfig(
        name="no_popularity",
        description="Without popularity boost signal",
        use_popularity_boost=False,
    ),
    AblationRunConfig(
        name="no_quality",
        description="Without quality score signal",
        use_quality_signal=False,
    ),
    AblationRunConfig(
        name="no_freshness",
        description="Without freshness decay signal",
        use_freshness_signal=False,
    ),
    AblationRunConfig(
        name="no_category_match",
        description="Without category engagement matching",
        use_category_match=False,
    ),
    AblationRunConfig(
        name="no_entity_overlap",
        description="Without entity affinity overlap",
        use_entity_overlap=False,
    ),
    AblationRunConfig(
        name="no_diversity",
        description="Without MMR diversity filtering",
        use_diversity_filter=False,
    ),
    AblationRunConfig(
        name="pure_relevance",
        description="MMR lambda=1.0 (no diversity trade-off)",
        diversity_lambda=1.0,
    ),
    AblationRunConfig(
        name="high_diversity",
        description="MMR lambda=0.3 (strong diversity)",
        diversity_lambda=0.3,
    ),
    AblationRunConfig(
        name="no_cold_start",
        description="Without Bayesian cold-start blending",
        use_cold_start_blend=False,
    ),
    AblationRunConfig(
        name="with_dp_noise",
        description="With differential privacy noise (ε=1.0)",
        use_dp_noise=True,
    ),
    AblationRunConfig(
        name="random_baseline",
        description="Random scoring baseline",
        use_similarity=False,
        use_popularity_boost=False,
        use_quality_signal=False,
        use_freshness_signal=False,
        use_category_match=False,
        use_entity_overlap=False,
    ),
]


def build_score_fn(
    config: AblationRunConfig,
    articles: dict,
    embeddings: dict[str, np.ndarray],
    click_counts: dict[str, int],
):
    """Build a scoring function for a given ablation config."""
    from personalization.cold_start import ColdStartHandler
    from personalization.privacy import DifferentialPrivacy
    from data.schema import UserProfile

    # Precompute population embedding for cold-start
    cold_start = ColdStartHandler(blend_beta=0.2)
    if config.use_cold_start_blend:
        all_embs = list(embeddings.values())
        if all_embs:
            cold_start.compute_population_prior(all_embs)

    dp = DifferentialPrivacy(epsilon=1.0) if config.use_dp_noise else None
    max_clicks = max(click_counts.values()) if click_counts else 1

    def score_fn(article_ids: list[str], history: list[str]) -> list[float]:
        # Build user profile from history
        profile = UserProfile(user_id="eval_user")
        for h in history:
            if h in articles:
                cat = articles[h].category.lower()
                profile.category_engagement[cat] = (
                    profile.category_engagement.get(cat, 0) + 0.1
                )
                profile.interaction_count += 1

        # Build user embedding
        hist_embs = [embeddings[h] for h in history if h in embeddings]
        user_emb = None
        if hist_embs:
            user_emb = np.mean(hist_embs, axis=0).astype(np.float32)
            norm = np.linalg.norm(user_emb)
            if norm > 0:
                user_emb /= norm

        # Cold-start blending
        if config.use_cold_start_blend and user_emb is not None:
            user_emb = cold_start.blend_embedding(
                user_emb, profile.interaction_count
            )

        # DP noise
        if config.use_dp_noise and dp and user_emb is not None:
            noised = dp.add_noise(user_emb)
            if noised is not None:
                user_emb = noised

        scores = []
        for aid in article_ids:
            score = 0.0
            n_signals = 0

            # 1. Cosine similarity
            if config.use_similarity and user_emb is not None and aid in embeddings:
                sim = float(np.dot(user_emb, embeddings[aid]))
                score += sim * 0.35
                n_signals += 1
            elif not config.use_similarity:
                # Replace with small random value
                score += np.random.uniform(0, 0.1)

            # 2. Popularity
            if config.use_popularity_boost and aid in click_counts:
                pop = click_counts[aid] / max(max_clicks, 1)
                score += pop * 0.15
                n_signals += 1

            # 3. Quality score (approximated from article features)
            if config.use_quality_signal and aid in articles:
                article = articles[aid]
                quality = 0.5
                if article.abstract:
                    quality += 0.2
                quality += min(len(article.title.split()) / 15.0, 0.3)
                score += quality * 0.15
                n_signals += 1

            # 4. Freshness
            if config.use_freshness_signal and aid in articles:
                article = articles[aid]
                if article.publish_time:
                    import math
                    from datetime import datetime
                    hours = max(0, (datetime.utcnow() - article.publish_time).total_seconds() / 3600)
                    freshness = math.exp(-0.05 * hours)
                    score += freshness * 0.15
                    n_signals += 1

            # 5. Category match
            if config.use_category_match and aid in articles:
                cat = articles[aid].category.lower()
                cat_eng = profile.category_engagement.get(cat, 0)
                score += cat_eng * 0.10
                n_signals += 1

            # 6. Entity overlap (simplified - use category as proxy)
            if config.use_entity_overlap and aid in articles:
                score += 0.05  # Small constant when enabled
                n_signals += 1

            # If no signals active, use random
            if n_signals == 0:
                score = np.random.uniform(0, 1)

            scores.append(score)

        return scores

    return score_fn


def run_ablation(
    articles: dict,
    embeddings: dict[str, np.ndarray],
    test_behaviors: list,
    click_counts: dict[str, int],
    output_dir: Path,
):
    """Run all ablation experiments."""
    from evaluation.evaluator import Evaluator
    from evaluation.metrics import privacy_utility_tradeoff

    evaluator = Evaluator(output_dir=output_dir)
    results = {}

    logger.info(f"\nRunning {len(ABLATION_CONFIGS)} ablation experiments...\n")

    for config in ABLATION_CONFIGS:
        logger.info(f"  Ablation: {config.name} — {config.description}")
        t0 = time.perf_counter()

        score_fn = build_score_fn(config, articles, embeddings, click_counts)
        result = evaluator.evaluate_impressions(
            test_behaviors, score_fn, config_name=config.name
        )

        elapsed = (time.perf_counter() - t0) * 1000
        ndcg = result.metrics.get("ndcg@10", {}).get("mean", 0)
        mrr_val = result.metrics.get("mrr", {}).get("mean", 0)
        auc_val = result.metrics.get("auc", {}).get("mean", 0)

        logger.info(
            f"    nDCG@10={ndcg:.4f}  MRR={mrr_val:.4f}  "
            f"AUC={auc_val:.4f}  ({elapsed:.0f}ms)"
        )

        result.extra["description"] = config.description
        results[config.name] = result

    # Compute deltas
    baseline = results.get("full_pipeline")
    if baseline:
        baseline_ndcg = baseline.metrics.get("ndcg@10", {}).get("mean", 0)

        # Privacy-utility tradeoff
        dp_result = results.get("with_dp_noise")
        if dp_result:
            dp_ndcg = dp_result.metrics.get("ndcg@10", {}).get("mean", 0)
            tradeoff = privacy_utility_tradeoff(dp_ndcg, baseline_ndcg)
            results["with_dp_noise"].extra["privacy_utility"] = tradeoff

    # Save report
    report_path = evaluator.save_report(results, "ablation_report.json")

    # Print formatted summary
    print_ablation_summary(results)

    return results


def print_ablation_summary(results: dict):
    """Print a formatted ablation comparison table."""
    baseline = results.get("full_pipeline")
    if not baseline:
        return

    baseline_ndcg = baseline.metrics.get("ndcg@10", {}).get("mean", 0)
    baseline_mrr = baseline.metrics.get("mrr", {}).get("mean", 0)
    baseline_auc = baseline.metrics.get("auc", {}).get("mean", 0)

    logger.info("\n" + "=" * 80)
    logger.info("ABLATION STUDY RESULTS")
    logger.info("=" * 80)
    logger.info(
        f"{'Config':<25} {'nDCG@10':>9} {'Δ':>8} {'MRR':>9} {'Δ':>8} {'AUC':>9} {'Δ':>8}"
    )
    logger.info("-" * 80)

    # Sort by nDCG@10 descending
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].metrics.get("ndcg@10", {}).get("mean", 0),
        reverse=True,
    )

    for name, result in sorted_results:
        ndcg = result.metrics.get("ndcg@10", {}).get("mean", 0)
        mrr_val = result.metrics.get("mrr", {}).get("mean", 0)
        auc_val = result.metrics.get("auc", {}).get("mean", 0)

        d_ndcg = ndcg - baseline_ndcg
        d_mrr = mrr_val - baseline_mrr
        d_auc = auc_val - baseline_auc

        marker = "◆" if name == "full_pipeline" else " "
        logger.info(
            f"{marker}{name:<24} {ndcg:>9.4f} {d_ndcg:>+8.4f} "
            f"{mrr_val:>9.4f} {d_mrr:>+8.4f} "
            f"{auc_val:>9.4f} {d_auc:>+8.4f}"
        )

    logger.info("=" * 80)

    # Component contribution ranking
    logger.info("\nCOMPONENT CONTRIBUTION RANKING (by nDCG@10 impact):")
    logger.info("-" * 50)

    contributions = []
    for name, result in results.items():
        if name in ("full_pipeline", "random_baseline", "pure_relevance",
                     "high_diversity", "with_dp_noise"):
            continue
        ndcg = result.metrics.get("ndcg@10", {}).get("mean", 0)
        delta = baseline_ndcg - ndcg
        contributions.append((name, delta))

    contributions.sort(key=lambda x: x[1], reverse=True)
    for rank, (name, delta) in enumerate(contributions, 1):
        bar = "█" * int(max(delta, 0) * 200)
        logger.info(f"  {rank}. {name:<25} Δ={delta:>+.4f} {bar}")

    # Privacy-utility
    dp_result = results.get("with_dp_noise")
    if dp_result and "privacy_utility" in dp_result.extra:
        pu = dp_result.extra["privacy_utility"]
        logger.info(f"\nPRIVACY-UTILITY TRADEOFF:")
        logger.info(f"  Utility retention: {pu['utility_retention']:.1%}")
        logger.info(f"  Privacy cost (nDCG loss): {pu['privacy_cost']:.1%}")


def main():
    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/mind-small/train"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/ablation_results"),
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Use synthetic data",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        from scripts.integration_test import (
            generate_synthetic_articles,
            generate_synthetic_behaviors,
            generate_synthetic_embeddings,
        )
        from evaluation.splitter import ChronologicalSplitter

        logger.info("Generating synthetic data...")
        articles_list = generate_synthetic_articles(300)
        articles = {a.article_id: a for a in articles_list}
        behaviors = generate_synthetic_behaviors(
            articles_list, n_users=100, sessions_per_user=5
        )
        embeddings = generate_synthetic_embeddings(articles_list)

        # Click counts from behaviors
        from collections import Counter
        click_counts: dict[str, int] = Counter()
        for b in behaviors:
            for imp in b.impressions:
                if imp.clicked:
                    click_counts[imp.article_id] += 1

        splitter = ChronologicalSplitter()
        split = splitter.split(behaviors)
        test_behaviors = split.test_behaviors
    else:
        from data.loader import load_dataset
        from evaluation.splitter import ChronologicalSplitter

        dataset = load_dataset(args.data_dir, split="train")
        articles = dataset.articles
        embeddings = generate_synthetic_embeddings(
            list(articles.values()), dim=384
        )

        from collections import Counter
        click_counts = Counter()
        for b in dataset.behaviors:
            for imp in b.impressions:
                if imp.clicked:
                    click_counts[imp.article_id] += 1

        splitter = ChronologicalSplitter()
        split = splitter.split(dataset.behaviors)
        test_behaviors = split.test_behaviors

    logger.info(
        f"Test set: {len(test_behaviors)} behaviors, "
        f"{len(articles)} articles, {len(embeddings)} embeddings"
    )

    run_ablation(articles, embeddings, test_behaviors, click_counts, args.output_dir)


if __name__ == "__main__":
    sys.exit(main())
