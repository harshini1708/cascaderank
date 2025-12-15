"""
Recommender — end-to-end recommendation orchestrator.

Wires all components together into a single recommend() call:
  1. Resolve user profile (cold-start-aware)
  2. Compute/blend user embedding (with DP noise if server-side)
  3. Retrieve candidates (ANN + Popularity + Editorial)
  4. Build features
  5. Stage 2: Lightweight ranking (LightGBM)
  6. Stage 3: LLM reranking (optional)
  7. Stage 4: Diversity filtering
  8. Return final recommendations

This is the class that the FastAPI serving layer calls.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from cache.manager import TieredCacheManager
from data.schema import (
    Candidate,
    PipelineDebugInfo,
    RecommendationRequest,
    RecommendationResponse,
    RecommendedArticle,
    ScoredCandidate,
    UserProfile,
)
from personalization.cold_start import ColdStartHandler
from personalization.privacy import DifferentialPrivacy
from personalization.user_modeler import UserModeler
from ranking.diversity_filter import DiversityFilter
from ranking.feature_builder import FeatureBuilder
from ranking.lightweight_ranker import LightweightRanker
from ranking.llm_reranker import LLMReranker
from retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)


class Recommender:
    """End-to-end recommendation engine.

    Single entry point for generating personalized recommendations.
    Handles the complete pipeline from user profile resolution through
    multi-stage ranking to final recommendation delivery.

    Args:
        cache: Tiered cache manager.
        retriever: Hybrid candidate retriever.
        feature_builder: Ranking feature builder.
        ranker: LightGBM lightweight ranker.
        reranker: LLM-based reranker.
        diversity_filter: MMR diversity filter.
        user_modeler: User embedding/profile modeler.
        cold_start: Cold-start handler.
        dp: Differential privacy module.
        enriched_articles: article_id → EnrichedArticle cache (in-memory).
    """

    def __init__(
        self,
        cache: Optional[TieredCacheManager] = None,
        retriever: Optional[HybridRetriever] = None,
        feature_builder: Optional[FeatureBuilder] = None,
        ranker: Optional[LightweightRanker] = None,
        reranker: Optional[LLMReranker] = None,
        diversity_filter: Optional[DiversityFilter] = None,
        user_modeler: Optional[UserModeler] = None,
        cold_start: Optional[ColdStartHandler] = None,
        dp: Optional[DifferentialPrivacy] = None,
        enriched_articles: Optional[dict] = None,
    ):
        self.cache = cache or TieredCacheManager()
        self.retriever = retriever or HybridRetriever()
        self.feature_builder = feature_builder or FeatureBuilder()
        self.ranker = ranker or LightweightRanker()
        self.reranker = reranker or LLMReranker(skip_reranking=True)
        self.diversity_filter = diversity_filter or DiversityFilter()
        self.user_modeler = user_modeler or UserModeler()
        self.cold_start = cold_start or ColdStartHandler()
        self.dp = dp or DifferentialPrivacy()
        self.enriched_articles = enriched_articles or {}

        self._total_requests: int = 0
        self._total_latency_ms: float = 0

    def recommend(
        self,
        request: RecommendationRequest,
    ) -> RecommendationResponse:
        """Generate recommendations for a user.

        Full pipeline: profile → retrieval → ranking → diversity → response.

        Args:
            request: Recommendation request with user_id, k, and options.

        Returns:
            RecommendationResponse with ranked articles and debug info.
        """
        start = time.perf_counter()
        stage_timings: dict[str, float] = {}

        # ── 1. Resolve user profile ──
        t0 = time.perf_counter()
        profile = self._resolve_profile(request.user_id)
        stage_timings["profile_resolution"] = (time.perf_counter() - t0) * 1000

        # ── 2. Compute user embedding ──
        t0 = time.perf_counter()
        user_embedding = self._get_user_embedding(profile)
        stage_timings["user_embedding"] = (time.perf_counter() - t0) * 1000

        # ── 3. Retrieve candidates ──
        t0 = time.perf_counter()
        candidates = self.retriever.retrieve_sync(
            user_profile=profile,
            user_embedding=user_embedding,
            exclude_ids=self.cache.get_suppressed_articles(request.user_id),
        )
        stage_timings["retrieval"] = (time.perf_counter() - t0) * 1000

        if not candidates:
            return self._empty_response(request, start, stage_timings)

        # ── 4. Build features ──
        t0 = time.perf_counter()
        embeddings_map = self._get_candidate_embeddings(candidates)
        features, feature_names = self.feature_builder.build_features_batch(
            user_profile=profile,
            candidates=candidates,
            enriched_map=self.enriched_articles,
            embeddings_map=embeddings_map,
            user_embedding=user_embedding,
        )
        stage_timings["feature_building"] = (time.perf_counter() - t0) * 1000

        # ── 5. Stage 2: Lightweight Ranking ──
        t0 = time.perf_counter()
        if self.ranker.is_trained:
            scored = self.ranker.rank(candidates, features)
        else:
            # Fallback: use retrieval scores
            scored = [
                ScoredCandidate(
                    article_id=c.article_id,
                    source=c.source,
                    retrieval_score=c.retrieval_score,
                    stage2_score=c.retrieval_score,
                )
                for c in candidates
            ]
            scored.sort(key=lambda s: s.stage2_score or 0, reverse=True)
            scored = scored[:100]
        stage_timings["stage2_ranking"] = (time.perf_counter() - t0) * 1000

        # ── 6. Stage 3: LLM Reranking ──
        t0 = time.perf_counter()
        article_texts = {
            aid: ea.article.title
            for aid, ea in self.enriched_articles.items()
            if hasattr(ea, "article")
        }
        reranked = self.reranker.rerank(
            scored, profile, article_texts=article_texts
        )
        stage_timings["stage3_reranking"] = (time.perf_counter() - t0) * 1000

        # ── 7. Stage 4: Diversity Filtering ──
        t0 = time.perf_counter()
        article_publishers = {
            aid: ea.article.publisher or "unknown"
            for aid, ea in self.enriched_articles.items()
            if hasattr(ea, "article")
        }
        article_categories = {
            aid: ea.article.category
            for aid, ea in self.enriched_articles.items()
            if hasattr(ea, "article")
        }
        final = self.diversity_filter.filter(
            reranked,
            embeddings=embeddings_map,
            article_publishers=article_publishers,
            article_categories=article_categories,
            k=request.num_recommendations,
        )
        stage_timings["stage4_diversity"] = (time.perf_counter() - t0) * 1000

        # ── Build response ──
        total_ms = (time.perf_counter() - start) * 1000
        self._total_requests += 1
        self._total_latency_ms += total_ms

        response = self._build_response(
            request, final, total_ms, stage_timings, len(candidates)
        )

        logger.info(
            f"Recommend for {request.user_id}: "
            f"{len(final)} articles in {total_ms:.0f}ms "
            f"(retrieval: {stage_timings['retrieval']:.0f}ms, "
            f"ranking: {stage_timings['stage2_ranking']:.0f}ms)"
        )

        return response

    def record_interaction(
        self,
        user_id: str,
        article_id: str,
        article_embedding: Optional[np.ndarray] = None,
        article_category: str = "unknown",
        article_entities: Optional[list[tuple[str, float]]] = None,
    ) -> None:
        """Record a user interaction and update the profile.

        Updates: L1 history, user embedding, category engagement,
        entity affinity, suppression list.
        """
        # Update L1 cache
        self.cache.add_user_interaction(user_id, article_id)

        # Update user model
        profile = self._resolve_profile(user_id)

        if article_embedding is not None:
            self.user_modeler.update_profile_from_interaction(
                profile=profile,
                article_embedding=article_embedding,
                article_category=article_category,
                article_entities=article_entities or [],
                article_id=article_id,
            )

            # Save updated profile to L1
            self.cache.l1.set_user_profile_data(
                user_id,
                profile.model_dump(mode="json"),
            )

            # Update user embedding in L1
            user_emb = profile.get_embedding_numpy()
            if user_emb is not None:
                self.cache.set_user_embedding(user_id, user_emb)

        # Update popularity
        self.cache.increment_popularity(article_id, article_category)

    # ── Private helpers ─────────────────────────────────────────

    def _resolve_profile(self, user_id: str) -> UserProfile:
        """Resolve user profile from cache or create new."""
        profile_data = self.cache.l1.get_user_profile_data(user_id)
        if profile_data:
            try:
                return UserProfile.model_validate(profile_data)
            except Exception:
                pass

        # New user
        return UserProfile(user_id=user_id)

    def _get_user_embedding(self, profile: UserProfile) -> Optional[np.ndarray]:
        """Get user embedding, applying cold-start blending and DP noise."""
        # Get raw embedding from L1
        raw_emb = self.cache.get_user_embedding(profile.user_id)

        # Cold-start blending
        blended = self.cold_start.blend_embedding(
            raw_emb, profile.interaction_count
        )

        # Apply DP noise for server-side operations
        if blended is not None:
            noised = self.dp.add_noise(blended, profile)
            return noised if noised is not None else blended

        return blended

    def _get_candidate_embeddings(
        self, candidates: list[Candidate]
    ) -> dict[str, np.ndarray]:
        """Fetch embeddings for candidates from cache."""
        embeddings: dict[str, np.ndarray] = {}
        for c in candidates:
            emb = self.cache.get_embedding(c.article_id)
            if emb is not None:
                embeddings[c.article_id] = emb
        return embeddings

    def _build_response(
        self,
        request: RecommendationRequest,
        final_candidates: list[ScoredCandidate],
        total_ms: float,
        stage_timings: dict[str, float],
        total_retrieved: int,
    ) -> RecommendationResponse:
        """Build the API response object."""
        articles = []
        for i, sc in enumerate(final_candidates):
            enriched = self.enriched_articles.get(sc.article_id)
            articles.append(
                RecommendedArticle(
                    article_id=sc.article_id,
                    title=(
                        enriched.article.title
                        if enriched and hasattr(enriched, "article")
                        else "Unknown"
                    ),
                    category=(
                        enriched.article.category
                        if enriched and hasattr(enriched, "article")
                        else "unknown"
                    ),
                    score=sc.best_score,
                    rank=i + 1,
                    source=sc.source.value,
                    explanation=self._generate_explanation(sc),
                )
            )

        debug_info = None
        if request.debug:
            debug_info = PipelineDebugInfo(
                total_candidates_retrieved=total_retrieved,
                stage_timings=stage_timings,
                cache_stats=self.cache.stats if request.debug else None,
            )

        return RecommendationResponse(
            user_id=request.user_id,
            articles=articles,
            total_latency_ms=round(total_ms, 1),
            debug_info=debug_info,
        )

    def _empty_response(
        self,
        request: RecommendationRequest,
        start: float,
        stage_timings: dict[str, float],
    ) -> RecommendationResponse:
        """Build an empty response when no candidates are found."""
        total_ms = (time.perf_counter() - start) * 1000
        return RecommendationResponse(
            user_id=request.user_id,
            articles=[],
            total_latency_ms=round(total_ms, 1),
            debug_info=PipelineDebugInfo(
                total_candidates_retrieved=0,
                stage_timings=stage_timings,
            ) if request.debug else None,
        )

    @staticmethod
    def _generate_explanation(sc: ScoredCandidate) -> str:
        """Generate a brief explanation for why this article was recommended."""
        parts = []
        if sc.source:
            source_labels = {
                "ann": "Similar to your interests",
                "popularity": "Trending now",
                "editorial": "Editor's pick",
            }
            parts.append(source_labels.get(sc.source.value, "Recommended"))

        if sc.features:
            if sc.features.get("category_match", 0) > 0.5:
                parts.append("Matches your preferred topics")
            if sc.features.get("freshness_decay", 0) > 0.8:
                parts.append("Published recently")
            if sc.features.get("quality_score", 0) > 0.7:
                parts.append("High quality content")

        return " · ".join(parts) if parts else "Recommended for you"

    @property
    def stats(self) -> dict:
        return {
            "total_requests": self._total_requests,
            "avg_latency_ms": (
                round(self._total_latency_ms / self._total_requests, 1)
                if self._total_requests > 0
                else 0
            ),
            "ranker_trained": self.ranker.is_trained,
            "corpus_size": len(self.enriched_articles),
        }
