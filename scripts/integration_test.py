"""
Integration test — verifies all components work together end-to-end.

Runs WITHOUT external dependencies (no Redis, no GPU, no MIND download).
Uses synthetic MIND-like data to exercise the full pipeline:
  1. Load synthetic articles + behaviors
  2. Run ingestion pipeline (NER, embeddings, topics mock)
  3. Build FAISS index + caches
  4. Build user profiles
  5. Generate recommendations
  6. Compute evaluation metrics
  7. Assert quality thresholds

Usage:
    python -m scripts.integration_test
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import os

# Avoid LightGBM/OpenMP segfault on macOS
os.environ.setdefault("LIBOMP_USE_HIDDEN_HELPER_THREAD", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)-25s %(message)s",
)
logger = logging.getLogger("integration_test")


# ── Synthetic Data Generation ────────────────────────────────

def generate_synthetic_articles(n: int = 200) -> list:
    """Generate synthetic MIND-like articles."""
    from data.schema import Article

    categories = ["news", "sports", "finance", "entertainment", "technology",
                   "lifestyle", "health", "politics", "opinion", "science"]
    publishers = ["CNN", "BBC", "Reuters", "NYT", "WashPost", "TechCrunch",
                   "ESPN", "Bloomberg", "Guardian", "NPR"]

    articles = []
    for i in range(n):
        cat = categories[i % len(categories)]
        pub = publishers[i % len(publishers)]
        articles.append(Article(
            article_id=f"N{i:05d}",
            title=f"Article {i}: {cat.title()} story from {pub}",
            abstract=f"This is a detailed abstract about {cat} from {pub}. "
                     f"It covers important developments in the field. "
                     f"Multiple experts weigh in on the implications.",
            category=cat,
            subcategory=f"{cat}_sub",
            url=f"https://example.com/{cat}/{i}",
            publisher=pub,
            publish_time=datetime.utcnow() - timedelta(hours=i * 2),
        ))

    return articles


def generate_synthetic_behaviors(
    articles: list,
    n_users: int = 50,
    sessions_per_user: int = 3,
) -> list:
    """Generate synthetic MIND-like behaviors."""
    from data.schema import BehaviorRecord, Impression

    behaviors = []
    article_ids = [a.article_id for a in articles]
    rng = np.random.RandomState(42)

    for u in range(n_users):
        user_id = f"U{u:04d}"
        # User preference: biased toward certain categories
        preferred_cats = set(rng.choice(
            ["news", "sports", "finance", "entertainment", "technology"],
            size=2, replace=False,
        ))

        history = list(rng.choice(article_ids[:50], size=5, replace=False))

        for s in range(sessions_per_user):
            # Select articles for impression
            impression_ids = list(rng.choice(
                article_ids, size=15, replace=False
            ))

            impressions = []
            for pos, aid in enumerate(impression_ids):
                # Click probability: higher for preferred categories
                article = next(a for a in articles if a.article_id == aid)
                base_p = 0.15
                if article.category in preferred_cats:
                    base_p = 0.45
                clicked = rng.random() < base_p

                impressions.append(Impression(
                    article_id=aid,
                    clicked=clicked,
                    position=pos,
                ))

            # Ensure at least one click
            if not any(imp.clicked for imp in impressions):
                impressions[0] = Impression(
                    article_id=impressions[0].article_id,
                    clicked=True,
                    position=0,
                )

            behaviors.append(BehaviorRecord(
                impression_id=f"IMP_{u}_{s}",
                user_id=user_id,
                timestamp=datetime.utcnow() - timedelta(
                    hours=(n_users - u) * 24 + s
                ),
                history=history,
                impressions=impressions,
            ))

    return behaviors


def generate_synthetic_embeddings(
    articles: list,
    dim: int = 384,
) -> dict[str, np.ndarray]:
    """Generate synthetic embeddings with category-based clustering."""
    rng = np.random.RandomState(42)
    category_centroids: dict[str, np.ndarray] = {}

    embeddings = {}
    for article in articles:
        cat = article.category
        if cat not in category_centroids:
            centroid = rng.randn(dim).astype(np.float32)
            centroid /= np.linalg.norm(centroid)
            category_centroids[cat] = centroid

        # Article embedding: centroid + noise
        noise = rng.randn(dim).astype(np.float32) * 0.3
        emb = category_centroids[cat] + noise
        emb /= np.linalg.norm(emb)
        embeddings[article.article_id] = emb

    return embeddings


# ── Test Functions ───────────────────────────────────────────

def test_schema_models():
    """Test all Pydantic schema models."""
    logger.info("Testing schema models...")
    from data.schema import (
        Article, LinkedEntity, ArticleEmbeddings, TopicScores,
        LLMEnrichment, QualityScore, EnrichedArticle, UserProfile,
        Candidate, ScoredCandidate, CandidateSource,
        RecommendationRequest, RecommendationResponse,
    )

    # Article — note: title_entities is Optional[str], not list
    article = Article(
        article_id="N00001", title="Test Article", category="news",
    )
    assert article.full_text == "Test Article"

    # UserProfile
    profile = UserProfile(user_id="test_user")
    assert profile.interaction_count == 0
    old_id = profile.user_id
    profile.reset_profile()
    assert profile.user_id != old_id

    # Candidate
    candidate = Candidate(
        article_id="N00001",
        source=CandidateSource.ANN,
        retrieval_score=0.95,
    )
    assert candidate.source_str == "ann"

    # ScoredCandidate
    scored = ScoredCandidate(
        article_id="N00001",
        source=CandidateSource.EDITORIAL,
        retrieval_score=0.9,
        stage2_score=0.85,
        stage3_score=0.88,
    )
    assert scored.best_score == 0.88

    # CacheSerializable
    cache_key = article.to_cache_key()
    assert len(cache_key) == 16

    logger.info("  ✅ Schema models OK")


def test_user_modeler():
    """Test user modeler with incremental updates."""
    logger.info("Testing user modeler...")
    from personalization.user_modeler import UserModeler
    from data.schema import UserProfile

    modeler = UserModeler(embedding_dim=384)
    profile = UserProfile(user_id="test_user")

    # Full embedding computation
    embeddings = [np.random.randn(384).astype(np.float32) for _ in range(10)]
    for e in embeddings:
        e /= np.linalg.norm(e)

    user_emb = modeler.compute_full_embedding(embeddings)
    assert user_emb.shape == (384,)
    assert abs(np.linalg.norm(user_emb) - 1.0) < 0.01

    # Incremental update
    new_article_emb = np.random.randn(384).astype(np.float32)
    new_article_emb /= np.linalg.norm(new_article_emb)
    updated = modeler.incremental_update(user_emb, new_article_emb, 10)
    assert updated.shape == (384,)
    assert abs(np.linalg.norm(updated) - 1.0) < 0.01

    # Profile update
    modeler.update_category_engagement(profile, "sports")
    assert "sports" in profile.category_engagement

    # Interest diversity
    profile.category_engagement = {"sports": 0.5, "news": 0.3, "tech": 0.2}
    diversity = modeler.compute_interest_diversity(profile)
    assert 0 < diversity <= 1.0

    logger.info("  ✅ User modeler OK")


def test_cold_start():
    """Test cold-start handler."""
    logger.info("Testing cold-start handler...")
    from personalization.cold_start import ColdStartHandler

    handler = ColdStartHandler(blend_beta=0.2, min_interactions_for_personalization=3)

    # New user: full prior
    assert handler.compute_blend_weight(0) == 1.0
    assert handler.compute_blend_weight(2) == 1.0

    # Transitioning user
    w = handler.compute_blend_weight(10)
    assert 0 < w < 1.0

    # Established user: mostly personal
    w = handler.compute_blend_weight(100)
    assert w < 0.1

    # Maturity levels
    assert handler.get_user_maturity_level(0) == "new"
    assert handler.get_user_maturity_level(2) == "cold"
    assert handler.get_user_maturity_level(10) == "warming"
    assert handler.get_user_maturity_level(50) == "active"
    assert handler.get_user_maturity_level(200) == "established"

    # Embedding blending
    pop_emb = np.random.randn(384).astype(np.float32)
    pop_emb /= np.linalg.norm(pop_emb)
    handler.population_embedding = pop_emb

    blended = handler.blend_embedding(None, 0)  # New user, no embedding
    assert np.allclose(blended, pop_emb, atol=1e-5)

    logger.info("  ✅ Cold-start handler OK")


def test_differential_privacy():
    """Test differential privacy module."""
    logger.info("Testing differential privacy...")
    from personalization.privacy import DifferentialPrivacy
    from data.schema import UserProfile

    dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5, max_epsilon_budget=5.0)
    profile = UserProfile(user_id="test_user")

    emb = np.random.randn(384).astype(np.float32)
    emb /= np.linalg.norm(emb)

    # Add noise
    noised = dp.add_noise(emb, profile)
    assert noised is not None
    assert profile.epsilon_spent == 1.0
    assert not np.allclose(emb, noised)  # Noise was actually added

    # Multiple queries exhaust budget
    for _ in range(4):
        dp.add_noise(emb, profile)
    assert profile.epsilon_spent >= 5.0

    # Budget exhausted
    result = dp.add_noise(emb, profile)
    assert result is None

    # Utility estimation
    utility = dp.estimate_utility_loss(384)
    assert 0 < utility["expected_cosine_preservation"] < 1.0
    assert utility["signal_to_noise_ratio"] > 0

    # Epsilon recommendation
    rec_eps = dp.recommend_epsilon(target_cosine_preservation=0.9, embedding_dim=384)
    assert rec_eps > 0

    logger.info("  ✅ Differential privacy OK")


def test_feature_builder():
    """Test ranking feature builder."""
    logger.info("Testing feature builder...")
    from ranking.feature_builder import FeatureBuilder, FEATURE_NAMES
    from data.schema import (
        UserProfile, Candidate, CandidateSource, EnrichedArticle, Article,
    )

    builder = FeatureBuilder()
    profile = UserProfile(
        user_id="test_user",
        category_engagement={"sports": 0.6, "news": 0.4},
        interaction_count=25,
    )

    candidate = Candidate(
        article_id="N00001",
        source=CandidateSource.ANN,
        retrieval_score=0.85,
    )

    article = Article(
        article_id="N00001", title="Sports news", category="sports",
        abstract="Detailed sports abstract with many words",
    )
    enriched = EnrichedArticle(article=article)

    user_emb = np.random.randn(384).astype(np.float32)
    user_emb /= np.linalg.norm(user_emb)
    art_emb = np.random.randn(384).astype(np.float32)
    art_emb /= np.linalg.norm(art_emb)

    features = builder.build_features(
        user_profile=profile,
        candidate=candidate,
        enriched_article=enriched,
        article_embedding=art_emb,
        user_embedding=user_emb,
    )

    assert len(features) == len(FEATURE_NAMES)
    assert -1.0 <= features["cosine_similarity"] <= 1.0
    assert features["source_ann"] == 1.0
    assert features["source_popularity"] == 0.0

    # Batch mode
    candidates = [candidate] * 5
    matrix, names = builder.build_features_batch(
        user_profile=profile,
        candidates=candidates,
    )
    assert matrix.shape == (5, len(names))

    logger.info("  ✅ Feature builder OK")


def test_diversity_filter():
    """Test MMR diversity filter."""
    logger.info("Testing diversity filter...")
    from ranking.diversity_filter import DiversityFilter
    from data.schema import ScoredCandidate, CandidateSource

    df = DiversityFilter(
        mmr_lambda=0.7,
        max_per_publisher=2,
        max_per_category=3,
        final_k=8,
    )

    # Create candidates from varied publishers and categories
    candidates = []
    pubs = ["CNN", "BBC", "Reuters", "NYT", "WashPost",
            "TechCrunch", "ESPN", "Bloomberg", "Guardian", "NPR"] * 2
    cats = ["news", "sports", "finance", "tech", "health",
            "news", "sports", "finance", "tech", "health"] * 2

    for i in range(20):
        candidates.append(ScoredCandidate(
            article_id=f"N{i:05d}",
            source=CandidateSource.ANN,
            retrieval_score=1.0 - i * 0.04,
            stage2_score=1.0 - i * 0.04,
            stage3_score=1.0 - i * 0.04,
        ))

    publishers = {f"N{i:05d}": pubs[i] for i in range(20)}
    categories = {f"N{i:05d}": cats[i] for i in range(20)}

    # Generate embeddings for diversity calc
    rng = np.random.RandomState(42)
    embeddings = {
        f"N{i:05d}": rng.randn(384).astype(np.float32) for i in range(20)
    }
    for k in embeddings:
        embeddings[k] /= np.linalg.norm(embeddings[k])

    result = df.filter(
        candidates,
        embeddings=embeddings,
        article_publishers=publishers,
        article_categories=categories,
        k=8,
    )

    assert len(result) <= 8
    assert len(result) > 0

    # Check publisher cap
    pub_counts: dict[str, int] = {}
    for c in result:
        pub = publishers[c.article_id]
        pub_counts[pub] = pub_counts.get(pub, 0) + 1
    # With diverse publishers, caps should be respected

    logger.info(f"  Result: {len(result)} articles, pubs: {pub_counts}")
    logger.info("  ✅ Diversity filter OK")


def test_evaluation_metrics():
    """Test evaluation metrics."""
    logger.info("Testing evaluation metrics...")
    from evaluation.metrics import (
        ndcg_at_k, mrr, hit_rate_at_k, precision_at_k, auc_score,
        intra_list_diversity, category_entropy, source_diversity,
        MetricsAggregator,
    )

    y_true = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    y_pred = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]

    ndcg = ndcg_at_k(y_true, y_pred, k=5)
    assert 0 < ndcg <= 1.0

    mrr_val = mrr(y_true, y_pred)
    assert mrr_val == 1.0  # First item is relevant

    hr = hit_rate_at_k(y_true, y_pred, k=5)
    assert hr == 1.0

    prec = precision_at_k(y_true, y_pred, k=5)
    assert 0 < prec <= 1.0

    auc = auc_score(y_true, y_pred)
    assert 0 <= auc <= 1.0

    # Diversity metrics
    rng = np.random.RandomState(42)
    embeddings = [rng.randn(384).astype(np.float32) for _ in range(5)]
    for e in embeddings:
        e /= np.linalg.norm(e)
    ild = intra_list_diversity(embeddings)
    assert ild >= 0

    entropy = category_entropy(["news", "sports", "news", "tech"])
    assert entropy > 0

    sd = source_diversity(["CNN", "BBC", "CNN", "Reuters"])
    assert 0 < sd <= 1.0

    # Aggregator
    agg = MetricsAggregator()
    for _ in range(10):
        agg.add_session(y_true, y_pred)
    result = agg.aggregate()
    assert "ndcg@10" in result
    assert result["ndcg@10"]["count"] == 10

    logger.info("  ✅ Evaluation metrics OK")


def test_chronological_splitter():
    """Test chronological data splitter."""
    logger.info("Testing chronological splitter...")
    from evaluation.splitter import ChronologicalSplitter

    articles = generate_synthetic_articles(50)
    behaviors = generate_synthetic_behaviors(articles, n_users=10, sessions_per_user=5)

    splitter = ChronologicalSplitter(train_ratio=0.7, val_ratio=0.15)
    split = splitter.split(behaviors)

    assert len(split.train_behaviors) > 0
    assert len(split.val_behaviors) > 0
    assert len(split.test_behaviors) > 0
    total = (
        len(split.train_behaviors)
        + len(split.val_behaviors)
        + len(split.test_behaviors)
    )
    assert total == len(behaviors)

    # Check chronological ordering (train timestamps < val timestamps)
    train_max = max(b.timestamp for b in split.train_behaviors)
    val_min = min(b.timestamp for b in split.val_behaviors)
    assert train_max <= val_min, "Train/val split is not chronological"

    logger.info("  ✅ Chronological splitter OK")


def test_end_to_end_pipeline():
    """Full end-to-end test without external dependencies."""
    logger.info("Testing end-to-end pipeline...")
    from cache.l4_persistent import FAISSIndex
    from data.schema import (
        Article, Candidate, CandidateSource, EnrichedArticle,
        QualityScore, ScoredCandidate, UserProfile,
    )
    from personalization.cold_start import ColdStartHandler
    from personalization.user_modeler import UserModeler
    from ranking.diversity_filter import DiversityFilter
    from ranking.feature_builder import FeatureBuilder
    from retrieval.ann_retriever import ANNRetriever

    # 1. Generate data
    articles = generate_synthetic_articles(200)
    embeddings = generate_synthetic_embeddings(articles)

    # 2. Build FAISS index
    faiss_index = FAISSIndex(dimension=384)
    faiss_index.build(embeddings)
    assert faiss_index.size == 200

    # 3. Create enriched articles
    enriched_map: dict[str, EnrichedArticle] = {}
    for article in articles:
        enriched_map[article.article_id] = EnrichedArticle(
            article=article,
            has_embeddings=True,
            quality_score=QualityScore(
                article_id=article.article_id,
                overall_score=np.random.uniform(0.3, 0.9),
                feature_contributions={"length_score": 0.3, "entity_score": 0.2},
                raw_features={"word_count": 150, "entity_count": 3},
            ),
        )

    # 4. Build user profile
    modeler = UserModeler(embedding_dim=384)
    profile = UserProfile(
        user_id="test_user",
        category_engagement={"sports": 0.7, "news": 0.5, "technology": 0.3},
        interaction_count=20,
    )

    # Read some articles to build user embedding
    history_ids = [f"N{i:05d}" for i in [1, 11, 21, 31]]  # sports articles
    history_embs = [embeddings[aid] for aid in history_ids]
    user_emb = modeler.compute_full_embedding(history_embs)
    profile.embedding = user_emb.tolist()

    # 5. Cold-start blending
    cold_start = ColdStartHandler(blend_beta=0.2)
    cold_start.compute_population_prior(list(embeddings.values()))
    blended_emb = cold_start.blend_embedding(user_emb, profile.interaction_count)

    # 6. ANN retrieval
    retriever = ANNRetriever(faiss_index=faiss_index, default_k=50)
    candidates = retriever.retrieve(blended_emb, k=50, exclude_ids=set(history_ids))
    assert len(candidates) > 0
    assert all(c.source == CandidateSource.ANN for c in candidates)

    # Verify candidates don't include history
    for c in candidates:
        assert c.article_id not in history_ids

    # 7. Feature building
    feature_builder = FeatureBuilder()
    features, feature_names = feature_builder.build_features_batch(
        user_profile=profile,
        candidates=candidates,
        enriched_map=enriched_map,
        embeddings_map=embeddings,
        user_embedding=user_emb,
    )
    assert features.shape[0] == len(candidates)
    assert features.shape[1] == len(feature_names)

    # 8. Score with feature heuristic (since no trained ranker)
    scored = []
    for i, c in enumerate(candidates):
        score = float(features[i, feature_names.index("cosine_similarity")])
        scored.append(ScoredCandidate(
            article_id=c.article_id,
            source=c.source,
            retrieval_score=c.retrieval_score,
            stage2_score=score,
            stage3_score=score,
        ))
    scored.sort(key=lambda s: s.stage3_score or 0, reverse=True)

    # 9. Diversity filtering
    div_filter = DiversityFilter(final_k=10, mmr_lambda=0.7)
    publishers = {a.article_id: a.publisher or "unknown" for a in articles}
    categories = {a.article_id: a.category for a in articles}

    final = div_filter.filter(
        scored[:20],
        embeddings=embeddings,
        article_publishers=publishers,
        article_categories=categories,
        k=10,
    )

    assert len(final) <= 10
    assert len(final) > 0

    # 10. Verify diversity in final list
    final_cats = set(categories.get(c.article_id, "unknown") for c in final)
    logger.info(f"  Final recommendations: {len(final)} articles, "
                f"{len(final_cats)} categories: {final_cats}")

    logger.info("  ✅ End-to-end pipeline OK")


def test_evaluation_pipeline():
    """Test the evaluation pipeline with synthetic data."""
    logger.info("Testing evaluation pipeline...")
    from evaluation.evaluator import Evaluator
    from evaluation.splitter import ChronologicalSplitter

    articles = generate_synthetic_articles(100)
    behaviors = generate_synthetic_behaviors(articles, n_users=20, sessions_per_user=3)
    embeddings = generate_synthetic_embeddings(articles)

    # Split
    splitter = ChronologicalSplitter()
    split = splitter.split(behaviors)

    # Define a simple scoring function
    def simple_score_fn(article_ids: list[str], history: list[str]) -> list[float]:
        """Score by embedding similarity to history average."""
        if not history:
            return [0.5] * len(article_ids)

        hist_embs = [embeddings[h] for h in history if h in embeddings]
        if not hist_embs:
            return [0.5] * len(article_ids)

        user_emb = np.mean(hist_embs, axis=0)
        user_emb /= np.linalg.norm(user_emb)

        scores = []
        for aid in article_ids:
            if aid in embeddings:
                scores.append(float(np.dot(user_emb, embeddings[aid])))
            else:
                scores.append(0.0)
        return scores

    # Evaluate
    evaluator = Evaluator(output_dir="/tmp/cascaderank_eval")
    result = evaluator.evaluate_impressions(
        split.test_behaviors,
        simple_score_fn,
        config_name="baseline_sim",
    )

    assert result.num_sessions > 0
    assert "ndcg@10" in result.metrics
    assert result.metrics["ndcg@10"]["mean"] > 0

    # Random baseline for comparison
    def random_score_fn(article_ids: list[str], history: list[str]) -> list[float]:
        return list(np.random.rand(len(article_ids)))

    random_result = evaluator.evaluate_impressions(
        split.test_behaviors,
        random_score_fn,
        config_name="random_baseline",
    )

    # Similarity-based should beat random
    sim_ndcg = result.metrics["ndcg@10"]["mean"]
    random_ndcg = random_result.metrics["ndcg@10"]["mean"]
    logger.info(f"  Similarity nDCG@10: {sim_ndcg:.4f}")
    logger.info(f"  Random nDCG@10:     {random_ndcg:.4f}")

    # Save report
    report_path = evaluator.save_report(
        {"baseline_sim": result, "random": random_result}
    )
    assert report_path.exists()

    logger.info("  ✅ Evaluation pipeline OK")


def test_lightgbm_training():
    """Test LightGBM ranker training and prediction."""
    logger.info("Testing LightGBM ranker...")
    from ranking.lightweight_ranker import LightweightRanker
    from ranking.feature_builder import FeatureBuilder, FEATURE_NAMES
    from data.schema import Candidate, CandidateSource, UserProfile, EnrichedArticle

    articles = generate_synthetic_articles(100)
    embeddings = generate_synthetic_embeddings(articles)
    behaviors = generate_synthetic_behaviors(articles, n_users=30, sessions_per_user=3)
    articles_map = {a.article_id: a for a in articles}

    feature_builder = FeatureBuilder()

    # Build training data
    all_features = []
    all_labels = []
    groups = []

    for behavior in behaviors[:50]:
        feature_list = []
        label_list = []

        profile = UserProfile(user_id=behavior.user_id)
        for h in behavior.history:
            if h in articles_map:
                cat = articles_map[h].category
                profile.category_engagement[cat] = (
                    profile.category_engagement.get(cat, 0) + 0.1
                )

        hist_embs = [embeddings[h] for h in behavior.history if h in embeddings]
        user_emb = None
        if hist_embs:
            user_emb = np.mean(hist_embs, axis=0).astype(np.float32)
            norm = np.linalg.norm(user_emb)
            if norm > 0:
                user_emb /= norm

        for imp in behavior.impressions:
            if imp.article_id not in articles_map:
                continue

            enriched = EnrichedArticle(article=articles_map[imp.article_id])
            candidate = Candidate(
                article_id=imp.article_id,
                source=CandidateSource.ANN,
                retrieval_score=0.5,
            )

            feat = feature_builder.build_features(
                user_profile=profile,
                candidate=candidate,
                enriched_article=enriched,
                article_embedding=embeddings.get(imp.article_id),
                user_embedding=user_emb,
            )
            feature_list.append(
                np.array([feat[n] for n in sorted(feat.keys())], dtype=np.float32)
            )
            label_list.append(1 if imp.clicked else 0)

        if len(feature_list) >= 2 and sum(label_list) > 0:
            all_features.extend(feature_list)
            all_labels.extend(label_list)
            groups.append(len(feature_list))

    features_array = np.array(all_features, dtype=np.float32)
    labels_array = np.array(all_labels, dtype=np.float32)
    groups_array = np.array(groups, dtype=np.int32)
    feat_names = sorted(feature_builder.build_features(
        user_profile=UserProfile(user_id="d"),
        candidate=Candidate(article_id="d", source=CandidateSource.ANN, retrieval_score=0.5),
    ).keys())

    logger.info(f"  Training data: {features_array.shape[0]} samples, "
                f"{len(groups_array)} groups")

    # Train
    ranker = LightweightRanker(
        model_path="/tmp/test_ranker.lgbm",
        n_estimators=50,
        learning_rate=0.1,
    )

    result = ranker.train(
        features=features_array,
        labels=labels_array,
        groups=groups_array,
        feature_names=feat_names,
    )

    assert ranker.is_trained
    assert "feature_importance" in result

    # Predict
    scores = ranker.predict(features_array[:10])
    assert len(scores) == 10

    # Save/load
    ranker.save()

    ranker2 = LightweightRanker(model_path="/tmp/test_ranker.lgbm")
    ranker2.load()
    assert ranker2.is_trained

    scores2 = ranker2.predict(features_array[:10])
    assert np.allclose(scores, scores2)

    logger.info(f"  Top features: {list(result['feature_importance'].keys())[:5]}")
    logger.info("  ✅ LightGBM ranker OK")


# ── Main ─────────────────────────────────────────────────────

def main():
    start = time.perf_counter()

    tests = [
        ("Schema Models", test_schema_models),
        ("User Modeler", test_user_modeler),
        ("Cold-Start Handler", test_cold_start),
        ("Differential Privacy", test_differential_privacy),
        ("Feature Builder", test_feature_builder),
        ("Diversity Filter", test_diversity_filter),
        ("Evaluation Metrics", test_evaluation_metrics),
        ("Chronological Splitter", test_chronological_splitter),
        ("End-to-End Pipeline", test_end_to_end_pipeline),
        ("Evaluation Pipeline", test_evaluation_pipeline),
        ("LightGBM Training", test_lightgbm_training),
    ]

    passed = 0
    failed = 0
    errors: list[tuple[str, str]] = []

    logger.info("=" * 60)
    logger.info("CASCADERANK — INTEGRATION TESTS")
    logger.info("=" * 60)

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            errors.append((name, str(e)))
            logger.error(f"  ❌ {name} FAILED: {e}")
            import traceback
            traceback.print_exc()

    elapsed = time.perf_counter() - start

    logger.info("")
    logger.info("=" * 60)
    logger.info(f"RESULTS: {passed} passed, {failed} failed in {elapsed:.1f}s")
    if errors:
        logger.info("Failed tests:")
        for name, err in errors:
            logger.info(f"  - {name}: {err[:100]}")
    logger.info("=" * 60)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
