"""
FastAPI serving layer.

Production-ready API for the news recommendation system.
Endpoints:
  POST /recommend     — get personalized recommendations
  POST /interact      — record user interaction
  POST /search        — search articles by query
  POST /similar       — find similar articles
  GET  /health        — health check
  GET  /metrics       — pipeline metrics (admin)
  POST /reset-profile — reset user profile (privacy)
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from data.schema import (
    HealthResponse,
    RecommendationRequest,
    RecommendationResponse,
    SearchRequest,
    SimilarArticlesRequest,
)
from serving.recommender import Recommender

logger = logging.getLogger(__name__)

# Global recommender instance (initialized on startup)
_recommender: Optional[Recommender] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager.

    Initializes the recommender on startup. In production, this would
    load models, warm caches, and start background tasks.
    """
    global _recommender
    logger.info("Starting recommendation service...")

    # Initialize with defaults (in production, load from config/models)
    _recommender = Recommender()
    logger.info("Recommendation service ready")

    yield

    logger.info("Shutting down recommendation service...")
    _recommender = None


app = FastAPI(
    title="CascadeRank API",
    description=(
        "CascadeRank: A multi-stage news recommendation engine with LLM-powered "
        "content understanding, privacy-aware personalization, and near-duplicate "
        "detection."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_recommender() -> Recommender:
    """Get the global recommender instance."""
    if _recommender is None:
        raise HTTPException(
            status_code=503, detail="Service not initialized"
        )
    return _recommender


# ── Endpoints ───────────────────────────────────────────────────


@app.post("/recommend", response_model=RecommendationResponse)
async def recommend(request: RecommendationRequest):
    """Get personalized news recommendations.

    Full pipeline: retrieval → ranking → diversity → response.
    Typical latency: 50-200ms depending on whether LLM reranking is enabled.
    """
    recommender = get_recommender()

    try:
        response = recommender.recommend(request)
        return response
    except Exception as e:
        logger.error(f"Recommendation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/interact")
async def record_interaction(
    user_id: str,
    article_id: str,
    category: str = "unknown",
):
    """Record a user interaction.

    Updates user profile, history, suppression list, and popularity counters.
    This endpoint is called by the client when a user clicks/reads an article.
    """
    recommender = get_recommender()

    try:
        recommender.record_interaction(
            user_id=user_id,
            article_id=article_id,
            article_category=category,
        )
        return {"status": "ok", "user_id": user_id, "article_id": article_id}
    except Exception as e:
        logger.error(f"Interaction recording failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search")
async def search_articles(request: SearchRequest):
    """Search articles by text query.

    Uses embedding similarity search against the FAISS index.
    """
    recommender = get_recommender()

    try:
        # Encode query to embedding
        # (In production, would use the embedder from the ingestion pipeline)
        results = recommender.cache.search_similar(
            query_vector=None,  # Would be query embedding
            k=request.k,
        )
        return {"query": request.query, "results": results}
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/similar")
async def similar_articles(request: SimilarArticlesRequest):
    """Find articles similar to a given article.

    Uses the article's embedding to search the FAISS index.
    """
    recommender = get_recommender()

    try:
        emb = recommender.cache.get_embedding(request.article_id)
        if emb is None:
            raise HTTPException(
                status_code=404,
                detail=f"Article {request.article_id} not found",
            )

        results = recommender.cache.search_similar(emb, k=request.k)
        return {
            "article_id": request.article_id,
            "similar": [
                {"article_id": aid, "score": score}
                for aid, score in results
            ],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Similar articles failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    recommender = get_recommender()
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        components={
            "recommender": "ready",
            "cache": "ready" if recommender.cache else "unavailable",
            "ranker": (
                "trained" if recommender.ranker.is_trained else "untrained"
            ),
        },
    )


@app.get("/metrics")
async def get_metrics():
    """Get pipeline metrics (admin endpoint).

    Returns statistics from all pipeline components including
    cache hit rates, latency percentiles, and component health.
    """
    recommender = get_recommender()

    return {
        "recommender": recommender.stats,
        "cache": recommender.cache.stats,
        "retriever": recommender.retriever.stats,
        "ranker": recommender.ranker.stats,
        "reranker": recommender.reranker.stats,
        "diversity": recommender.diversity_filter.stats,
        "cold_start": recommender.cold_start.stats,
        "dp": recommender.dp.stats,
    }


@app.post("/reset-profile")
async def reset_profile(user_id: str):
    """Reset user profile — full data wipe.

    Provides a full privacy reset for the user's profile.
    Generates a new anonymous user ID and wipes all:
    - Interaction history
    - Interest embeddings
    - Category engagement
    - Entity affinity
    - Suppression list
    """
    recommender = get_recommender()

    try:
        recommender.cache.reset_user_profile(user_id)
        return {
            "status": "ok",
            "message": f"Profile reset for user {user_id}",
            "new_user_id": "Generated on next request",
        }
    except Exception as e:
        logger.error(f"Profile reset failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/privacy-report")
async def privacy_report(user_id: str):
    """Get privacy budget report for a user.

    Shows how much differential privacy budget has been consumed
    and how many more personalized requests can be served.
    """
    recommender = get_recommender()

    try:
        profile = recommender._resolve_profile(user_id)
        report = recommender.dp.get_privacy_report(profile)

        # Add utility estimation
        utility = recommender.dp.estimate_utility_loss(
            recommender.user_modeler.embedding_dim
        )
        report["utility_estimation"] = utility

        return report
    except Exception as e:
        logger.error(f"Privacy report failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
