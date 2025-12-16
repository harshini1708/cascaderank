"""
LightGBM Ranker Training — trains Stage 2 ranker on MIND click data.

Workflow:
  1. Load MIND dataset (articles + behaviors)
  2. Generate article embeddings (or load pre-computed)
  3. Build user profiles from history
  4. Chronological train/val split
  5. Build ranking features for each impression
  6. Train LightGBM LambdaRank
  7. Evaluate on validation set
  8. Save model + feature importance report

Usage:
    python -m scripts.train_ranker --data-dir data/mind-small --output-dir data/models

For quick testing with synthetic data:
    python -m scripts.train_ranker --synthetic
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)-25s %(message)s",
)
logger = logging.getLogger("train_ranker")


def build_ranking_dataset(
    behaviors: list,
    articles: dict,
    embeddings: dict[str, np.ndarray],
    user_profiles: dict,
    feature_builder,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build ranking dataset from MIND behaviors.

    Converts impression sessions into (features, labels, groups).

    Each behavior record = one ranking group.
    Each impression within a behavior = one training example.

    Returns:
        features: (n_samples, n_features) matrix
        labels: (n_samples,) binary relevance
        groups: (n_groups,) number of samples per group
        feature_names: list of feature names
    """
    from data.schema import Candidate, CandidateSource, UserProfile

    all_features: list[np.ndarray] = []
    all_labels: list[int] = []
    groups: list[int] = []

    for behavior in behaviors:
        if not behavior.impressions:
            continue

        # Get or create user profile
        profile = user_profiles.get(
            behavior.user_id,
            UserProfile(user_id=behavior.user_id)
        )

        # Build user embedding from history
        hist_embs = [
            embeddings[h] for h in behavior.history
            if h in embeddings
        ]
        user_emb = None
        if hist_embs:
            user_emb = np.mean(hist_embs, axis=0).astype(np.float32)
            norm = np.linalg.norm(user_emb)
            if norm > 0:
                user_emb /= norm

        # Build features for each impression
        impression_features = []
        impression_labels = []

        for imp in behavior.impressions:
            if imp.article_id not in articles:
                continue

            from data.schema import EnrichedArticle
            article = articles[imp.article_id]
            enriched = EnrichedArticle(article=article)

            candidate = Candidate(
                article_id=imp.article_id,
                source=CandidateSource.ANN,
                retrieval_score=0.5,
            )

            art_emb = embeddings.get(imp.article_id)

            feat = feature_builder.build_features(
                user_profile=profile,
                candidate=candidate,
                enriched_article=enriched,
                article_embedding=art_emb,
                user_embedding=user_emb,
            )

            feature_vec = np.array(
                [feat[name] for name in sorted(feat.keys())],
                dtype=np.float32,
            )
            impression_features.append(feature_vec)
            impression_labels.append(1 if imp.clicked else 0)

        if len(impression_features) < 2:
            continue

        # Skip groups with no positive examples
        if sum(impression_labels) == 0:
            continue

        all_features.extend(impression_features)
        all_labels.extend(impression_labels)
        groups.append(len(impression_features))

    if not all_features:
        raise ValueError("No training examples generated")

    feature_names = sorted(feature_builder.build_features(
        user_profile=UserProfile(user_id="dummy"),
        candidate=Candidate(
            article_id="dummy",
            source=CandidateSource.ANN,
            retrieval_score=0.5,
        ),
    ).keys())

    return (
        np.array(all_features, dtype=np.float32),
        np.array(all_labels, dtype=np.float32),
        np.array(groups, dtype=np.int32),
        feature_names,
    )


def build_user_profiles(
    behaviors: list,
    articles: dict,
) -> dict:
    """Build user profiles from behavior history."""
    from data.schema import UserProfile

    profiles: dict[str, UserProfile] = {}

    for behavior in behaviors:
        uid = behavior.user_id
        if uid not in profiles:
            profiles[uid] = UserProfile(user_id=uid)

        profile = profiles[uid]

        # Update from history
        for aid in behavior.history:
            if aid in articles:
                article = articles[aid]
                cat = article.category.lower()
                current = profile.category_engagement.get(cat, 0.0)
                profile.category_engagement[cat] = min(current + 0.05, 1.0)
                profile.interaction_count += 1
                if aid not in profile.suppressed_article_ids:
                    profile.history_article_ids.append(aid)
                    profile.suppressed_article_ids.add(aid)

    return profiles


def train_with_synthetic_data(output_dir: Path) -> None:
    """Quick training run with synthetic data."""
    from scripts.integration_test import (
        generate_synthetic_articles,
        generate_synthetic_behaviors,
        generate_synthetic_embeddings,
    )
    from ranking.feature_builder import FeatureBuilder
    from ranking.lightweight_ranker import LightweightRanker
    from evaluation.splitter import ChronologicalSplitter
    from evaluation.evaluator import Evaluator

    logger.info("Generating synthetic data...")
    articles_list = generate_synthetic_articles(300)
    articles = {a.article_id: a for a in articles_list}
    behaviors = generate_synthetic_behaviors(
        articles_list, n_users=100, sessions_per_user=5
    )
    embeddings = generate_synthetic_embeddings(articles_list)

    # Split
    logger.info("Splitting data chronologically...")
    splitter = ChronologicalSplitter(train_ratio=0.7, val_ratio=0.15)
    split = splitter.split(behaviors)

    # Build user profiles
    logger.info("Building user profiles...")
    user_profiles = build_user_profiles(split.train_behaviors, articles)

    # Build features
    feature_builder = FeatureBuilder()

    logger.info("Building training features...")
    train_features, train_labels, train_groups, feature_names = build_ranking_dataset(
        split.train_behaviors, articles, embeddings, user_profiles, feature_builder
    )
    logger.info(
        f"Training data: {train_features.shape[0]} samples, "
        f"{len(train_groups)} groups, {train_features.shape[1]} features"
    )

    logger.info("Building validation features...")
    val_features, val_labels, val_groups, _ = build_ranking_dataset(
        split.val_behaviors, articles, embeddings, user_profiles, feature_builder
    )
    logger.info(
        f"Validation data: {val_features.shape[0]} samples, "
        f"{len(val_groups)} groups"
    )

    # Train
    logger.info("Training LightGBM ranker...")
    ranker = LightweightRanker(
        model_path=output_dir / "ranker.lgbm",
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
    )

    train_result = ranker.train(
        features=train_features,
        labels=train_labels,
        groups=train_groups,
        feature_names=feature_names,
        val_features=val_features,
        val_labels=val_labels,
        val_groups=val_groups,
    )

    logger.info(f"Training complete: {train_result['n_estimators']} trees")
    logger.info("Feature importance:")
    for name, imp in list(train_result["feature_importance"].items())[:10]:
        logger.info(f"  {name:<25} {imp:.1f}")

    # Save
    ranker.save()
    logger.info(f"Model saved to {output_dir / 'ranker.lgbm'}")

    # Evaluate
    logger.info("Evaluating on test set...")

    def score_fn(article_ids, history):
        from data.schema import Candidate, CandidateSource, EnrichedArticle, UserProfile

        profile = UserProfile(user_id="eval_user")
        for h in history:
            if h in articles:
                cat = articles[h].category.lower()
                profile.category_engagement[cat] = profile.category_engagement.get(cat, 0) + 0.1

        hist_embs = [embeddings[h] for h in history if h in embeddings]
        user_emb = None
        if hist_embs:
            user_emb = np.mean(hist_embs, axis=0).astype(np.float32)
            norm = np.linalg.norm(user_emb)
            if norm > 0:
                user_emb /= norm

        candidates = []
        feat_list = []
        for aid in article_ids:
            c = Candidate(article_id=aid, source=CandidateSource.ANN, retrieval_score=0.5)
            candidates.append(c)

            enriched = EnrichedArticle(article=articles[aid]) if aid in articles else None
            f = feature_builder.build_features(
                user_profile=profile,
                candidate=c,
                enriched_article=enriched,
                article_embedding=embeddings.get(aid),
                user_embedding=user_emb,
            )
            feat_list.append(np.array([f[n] for n in feature_names], dtype=np.float32))

        feat_matrix = np.array(feat_list, dtype=np.float32)
        return list(ranker.predict(feat_matrix))

    evaluator = Evaluator(output_dir=output_dir / "eval_results")
    result = evaluator.evaluate_impressions(
        split.test_behaviors, score_fn, config_name="lightgbm_ranker"
    )

    # Random baseline
    def random_fn(article_ids, history):
        return list(np.random.rand(len(article_ids)))

    random_result = evaluator.evaluate_impressions(
        split.test_behaviors, random_fn, config_name="random_baseline"
    )

    # Print results
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)

    for metric in ["ndcg@5", "ndcg@10", "mrr", "auc"]:
        lgbm_val = result.metrics.get(metric, {}).get("mean", 0)
        rand_val = random_result.metrics.get(metric, {}).get("mean", 0)
        delta = lgbm_val - rand_val
        logger.info(
            f"  {metric:<12} LightGBM: {lgbm_val:.4f}  "
            f"Random: {rand_val:.4f}  "
            f"Δ: {delta:+.4f}"
        )

    # Save report
    report_path = evaluator.save_report(
        {"lightgbm_ranker": result, "random_baseline": random_result}
    )
    logger.info(f"\nReport saved to: {report_path}")


def train_with_mind_data(data_dir: Path, output_dir: Path) -> None:
    """Train ranker on actual MIND dataset."""
    from data.loader import load_dataset
    from ranking.feature_builder import FeatureBuilder
    from ranking.lightweight_ranker import LightweightRanker
    from evaluation.splitter import ChronologicalSplitter
    from evaluation.evaluator import Evaluator

    logger.info(f"Loading MIND data from {data_dir}...")
    dataset = load_dataset(data_dir, split="train")
    logger.info(
        f"Loaded: {dataset.num_articles} articles, "
        f"{dataset.num_behaviors} behaviors, "
        f"{dataset.num_users} users"
    )

    # Generate embeddings (or load pre-computed)
    embedding_path = output_dir / "embeddings.npz"
    if embedding_path.exists():
        logger.info("Loading pre-computed embeddings...")
        data = np.load(str(embedding_path), allow_pickle=True)
        embeddings = dict(zip(data["ids"], data["vectors"]))
    else:
        logger.info("Generating embeddings (this may take a while)...")
        from scripts.integration_test import generate_synthetic_embeddings
        embeddings = generate_synthetic_embeddings(
            list(dataset.articles.values()), dim=384
        )
        np.savez(
            str(embedding_path),
            ids=list(embeddings.keys()),
            vectors=list(embeddings.values()),
        )
        logger.info(f"Embeddings saved to {embedding_path}")

    # Split
    splitter = ChronologicalSplitter(train_ratio=0.8, val_ratio=0.1)
    split = splitter.split(dataset.behaviors, dataset.interactions)

    # Build profiles
    user_profiles = build_user_profiles(split.train_behaviors, dataset.articles)
    logger.info(f"Built {len(user_profiles)} user profiles")

    # Build features
    feature_builder = FeatureBuilder()

    logger.info("Building training features...")
    train_feat, train_labels, train_groups, feature_names = build_ranking_dataset(
        split.train_behaviors, dataset.articles, embeddings,
        user_profiles, feature_builder
    )

    logger.info("Building validation features...")
    val_feat, val_labels, val_groups, _ = build_ranking_dataset(
        split.val_behaviors, dataset.articles, embeddings,
        user_profiles, feature_builder
    )

    logger.info(
        f"Training: {train_feat.shape[0]} samples, {len(train_groups)} groups\n"
        f"Validation: {val_feat.shape[0]} samples, {len(val_groups)} groups"
    )

    # Train
    ranker = LightweightRanker(
        model_path=output_dir / "ranker.lgbm",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
    )

    train_result = ranker.train(
        features=train_feat,
        labels=train_labels,
        groups=train_groups,
        feature_names=feature_names,
        val_features=val_feat,
        val_labels=val_labels,
        val_groups=val_groups,
    )

    ranker.save()

    logger.info(f"Training complete: {train_result['n_estimators']} trees")
    logger.info("Top features:")
    for name, imp in list(train_result["feature_importance"].items())[:10]:
        logger.info(f"  {name:<25} {imp:.1f}")

    logger.info(f"Model saved to {output_dir / 'ranker.lgbm'}")


def main():
    parser = argparse.ArgumentParser(description="Train LightGBM ranker")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/mind-small/train"),
        help="Path to MIND dataset directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/models"),
        help="Output directory for trained model",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data (no MIND download needed)",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()

    if args.synthetic:
        train_with_synthetic_data(args.output_dir)
    else:
        if not args.data_dir.exists():
            logger.error(
                f"Data directory not found: {args.data_dir}\n"
                f"Run 'python -m data.download_mind' first, or use --synthetic"
            )
            return 1
        train_with_mind_data(args.data_dir, args.output_dir)

    elapsed = time.perf_counter() - start
    logger.info(f"\nTotal time: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
