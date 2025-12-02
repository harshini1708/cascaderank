"""
Pydantic v2 data models for the news recommendation system.

Every data object flowing through the pipeline is strictly typed. Each model
includes serialization helpers for caching (to_cache_key, from_cache) and
validates inputs via field_validator decorators.

Domain objects:
    - Article: Raw MIND article
    - LinkedEntity: Extracted + resolved entity
    - ArticleEmbeddings: Multi-representation embeddings
    - TopicScores: Zero-shot topic classification results
    - LLMEnrichment: LLM-generated article annotations
    - QualityScore: Composite content quality signal
    - DedupResult: Near-duplicate detection output
    - EnrichedArticle: Fully processed article (union of all signals)
    - Interaction: User-article interaction event
    - UserProfile: Privacy-aware user model
    - RecommendationRequest / RecommendationResponse: API contracts
    - Candidate / ScoredCandidate: Pipeline intermediaries
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid4

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator


# ──────────────────────────────────────────────────────────────────
# Base mixin for cache serialization
# ──────────────────────────────────────────────────────────────────

class CacheSerializable(BaseModel):
    """Mixin providing cache key generation and deserialization."""

    def to_cache_key(self) -> str:
        """Generate a deterministic cache key from identifying fields."""
        # Subclasses should override _cache_key_fields
        key_data = self._cache_key_data()
        raw = json.dumps(key_data, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _cache_key_data(self) -> dict[str, Any]:
        """Override in subclasses to specify which fields form the cache key."""
        return {"model": self.__class__.__name__}

    def to_cache_bytes(self) -> bytes:
        """Serialize to bytes for cache storage."""
        return self.model_dump_json().encode("utf-8")

    @classmethod
    def from_cache(cls, data: bytes | str) -> "CacheSerializable":
        """Deserialize from cached bytes or JSON string."""
        if isinstance(data, bytes):
            data = data.decode("utf-8")
        return cls.model_validate_json(data)


# ──────────────────────────────────────────────────────────────────
# Article & Content Models
# ──────────────────────────────────────────────────────────────────

class Article(CacheSerializable):
    """Raw article from the MIND dataset."""

    article_id: str = Field(..., description="MIND news ID, e.g. 'N12345'")
    title: str = Field(..., min_length=1, description="Article headline")
    abstract: Optional[str] = Field(None, description="Article abstract/summary")
    category: str = Field(..., description="Primary MIND category")
    subcategory: Optional[str] = Field(None, description="MIND subcategory")
    url: Optional[str] = Field(None, description="Source URL")
    title_entities: Optional[str] = Field(
        None, description="Raw MIND entity JSON for title"
    )
    abstract_entities: Optional[str] = Field(
        None, description="Raw MIND entity JSON for abstract"
    )
    publisher: Optional[str] = Field(None, description="Publishing source name")
    publish_time: Optional[datetime] = Field(None, description="Publication timestamp")

    def _cache_key_data(self) -> dict[str, Any]:
        return {"article_id": self.article_id}

    @field_validator("title")
    @classmethod
    def title_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Title cannot be empty or whitespace only")
        return v.strip()

    @property
    def full_text(self) -> str:
        """Concatenated title + abstract for embedding."""
        parts = [self.title]
        if self.abstract:
            parts.append(self.abstract)
        return " ".join(parts)


class EntityType(str, Enum):
    PERSON = "PER"
    ORGANIZATION = "ORG"
    LOCATION = "LOC"
    MISCELLANEOUS = "MISC"


class LinkedEntity(BaseModel):
    """An extracted and resolved entity mention."""

    text: str = Field(..., description="Surface text of the mention")
    entity_type: EntityType = Field(..., description="NER entity type")
    canonical_id: Optional[str] = Field(
        None, description="Canonical entity identifier"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Linking confidence score"
    )
    ticker_symbol: Optional[str] = Field(
        None, description="Stock ticker if entity is a public company"
    )
    disambiguation_method: str = Field(
        "embedding", description="'embedding' for easy cases, 'llm' for hard cases"
    )


class ArticleEmbeddings(CacheSerializable):
    """Multi-representation embeddings for an article."""

    article_id: str
    title_embedding: list[float] = Field(..., description="Title-only embedding")
    abstract_embedding: Optional[list[float]] = Field(
        None, description="Abstract-only embedding"
    )
    combined_embedding: list[float] = Field(
        ..., description="Title + abstract concatenated embedding"
    )
    dimension: int = Field(..., description="Embedding dimensionality")
    model_name: str = Field(..., description="Model used for generation")
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def _cache_key_data(self) -> dict[str, Any]:
        return {"article_id": self.article_id, "model": self.model_name}

    def get_combined_numpy(self) -> np.ndarray:
        """Return combined embedding as numpy array."""
        return np.array(self.combined_embedding, dtype=np.float32)

    def get_title_numpy(self) -> np.ndarray:
        """Return title embedding as numpy array."""
        return np.array(self.title_embedding, dtype=np.float32)

    def get_freshness_weighted(
        self, reference_time: datetime, decay_lambda: float = 0.1
    ) -> np.ndarray:
        """Return combined embedding scaled by time-decay factor.

        The vector is scaled by exp(-λ * hours_since_creation), so newer
        articles have stronger influence in retrieval.
        """
        hours = (reference_time - self.created_at).total_seconds() / 3600
        decay = np.exp(-decay_lambda * max(hours, 0))
        return self.get_combined_numpy() * decay


class TopicScores(CacheSerializable):
    """Zero-shot topic classification results."""

    article_id: str
    scores: dict[str, float] = Field(
        ..., description="Topic name → confidence score"
    )
    model_name: str = Field(default="facebook/bart-large-mnli")
    threshold_applied: float = Field(
        default=0.3, description="Minimum confidence threshold"
    )

    def _cache_key_data(self) -> dict[str, Any]:
        return {"article_id": self.article_id}

    @property
    def top_topic(self) -> tuple[str, float]:
        """Return the highest-scoring topic."""
        return max(self.scores.items(), key=lambda x: x[1])

    @property
    def active_topics(self) -> list[str]:
        """Topics above the threshold."""
        return [t for t, s in self.scores.items() if s >= self.threshold_applied]


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"


class LLMEnrichment(CacheSerializable):
    """LLM-generated article annotations."""

    article_id: str
    key_phrases: list[str] = Field(
        ..., max_length=10, description="5-10 extractive key phrases"
    )
    reading_level: str = Field(
        ..., description="casual | intermediate | advanced"
    )
    sentiment: SentimentLabel = Field(
        ..., description="Overall sentiment toward main entities"
    )
    entity_sentiments: Optional[dict[str, SentimentLabel]] = Field(
        None, description="Per-entity sentiment (crucial for Stocks)"
    )
    one_line_summary: str = Field(
        ..., description="Notification-style one-line summary"
    )
    llm_quality_score: float = Field(
        ..., ge=0.0, le=1.0, description="LLM-assessed content quality"
    )
    backend_used: str = Field(..., description="'local' | 'openai'")
    latency_ms: float = Field(..., description="LLM inference latency")

    def _cache_key_data(self) -> dict[str, Any]:
        return {"article_id": self.article_id}


class QualityScore(CacheSerializable):
    """Composite content quality signal."""

    article_id: str
    overall_score: float = Field(
        ..., ge=0.0, le=1.0, description="Calibrated quality score"
    )
    feature_contributions: dict[str, float] = Field(
        ..., description="Per-feature contribution to final score"
    )
    raw_features: dict[str, float] = Field(
        ..., description="Raw feature values before weighting"
    )

    def _cache_key_data(self) -> dict[str, Any]:
        return {"article_id": self.article_id}


class DedupResult(CacheSerializable):
    """Near-duplicate detection output for an article."""

    article_id: str
    cluster_id: str = Field(
        ..., description="Duplicate cluster identifier"
    )
    is_canonical: bool = Field(
        ..., description="Whether this is the canonical article in the cluster"
    )
    duplicate_ids: list[str] = Field(
        default_factory=list,
        description="IDs of other articles in the same cluster",
    )
    minhash_similarity: Optional[float] = Field(
        None, description="Jaccard similarity from MinHash stage"
    )
    semantic_similarity: Optional[float] = Field(
        None, description="Cosine similarity from embedding verification"
    )

    def _cache_key_data(self) -> dict[str, Any]:
        return {"article_id": self.article_id}


class EnrichedArticle(CacheSerializable):
    """Fully processed article — the union of all ingestion pipeline outputs.

    This is the canonical representation stored in L3/L4 and used by
    the ranking pipeline.
    """

    # Core article data
    article: Article

    # NER + Entity Linking
    entities: list[LinkedEntity] = Field(default_factory=list)

    # Embeddings (stored separately for efficiency, referenced here)
    has_embeddings: bool = False
    embedding_model: Optional[str] = None

    # Topics
    topic_scores: Optional[TopicScores] = None

    # LLM enrichment
    llm_enrichment: Optional[LLMEnrichment] = None

    # Quality
    quality_score: Optional[QualityScore] = None

    # Dedup
    dedup_result: Optional[DedupResult] = None

    # Pipeline metadata
    ingested_at: datetime = Field(default_factory=datetime.utcnow)
    pipeline_latency_ms: Optional[float] = None
    pipeline_stages_completed: list[str] = Field(default_factory=list)

    def _cache_key_data(self) -> dict[str, Any]:
        return {"article_id": self.article.article_id}

    @property
    def article_id(self) -> str:
        return self.article.article_id

    @property
    def is_fully_enriched(self) -> bool:
        """Check if all pipeline stages completed."""
        expected = {"ner", "embedding", "topic", "llm", "quality", "dedup"}
        return expected.issubset(set(self.pipeline_stages_completed))


# ──────────────────────────────────────────────────────────────────
# User & Interaction Models
# ──────────────────────────────────────────────────────────────────

class InteractionType(str, Enum):
    CLICK = "click"
    READ = "read"
    SKIP = "skip"
    SHARE = "share"
    SAVE = "save"


class Interaction(CacheSerializable):
    """A user–article interaction event (from MIND behaviors)."""

    user_id: str
    article_id: str
    interaction_type: InteractionType = InteractionType.CLICK
    timestamp: datetime
    dwell_time_seconds: Optional[float] = Field(
        None, description="Time spent reading (if available)"
    )
    position: Optional[int] = Field(
        None, description="Position in the impression list"
    )

    def _cache_key_data(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "article_id": self.article_id,
            "ts": str(self.timestamp),
        }


class Impression(BaseModel):
    """A single impression from MIND — an article shown to a user with click label."""

    article_id: str
    clicked: bool
    position: int


class BehaviorRecord(BaseModel):
    """A user behavior record from MIND — one impression session.

    Each row in behaviors.tsv becomes one BehaviorRecord.
    """

    impression_id: str
    user_id: str
    timestamp: datetime
    history: list[str] = Field(
        default_factory=list,
        description="Ordered list of previously clicked article IDs",
    )
    impressions: list[Impression] = Field(
        ..., description="Articles shown in this impression with click labels"
    )


class UserProfile(CacheSerializable):
    """Privacy-aware user model.

    In production, this lives entirely on-device (L1 cache). Only the
    noised embedding vector is ever transmitted server-side.
    """

    user_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="Random UUID — not linked to any account",
    )
    embedding: Optional[list[float]] = Field(
        None, description="User interest embedding (may be DP-noised)"
    )
    embedding_dimension: Optional[int] = None
    category_engagement: dict[str, float] = Field(
        default_factory=dict,
        description="Category → engagement rate",
    )
    entity_affinity: dict[str, float] = Field(
        default_factory=dict,
        description="Entity canonical ID → affinity score",
    )
    interaction_count: int = Field(
        default=0, description="Total interactions for cold-start blending"
    )
    history_article_ids: list[str] = Field(
        default_factory=list,
        description="Recent article IDs (most recent first)",
    )
    suppressed_article_ids: set[str] = Field(
        default_factory=set,
        description="Articles already seen — prevent re-recommendation",
    )
    interest_segment: Optional[str] = Field(
        None, description="Cluster label for collaborative signals"
    )
    last_active: Optional[datetime] = None
    epsilon_spent: float = Field(
        default=0.0, description="Cumulative privacy budget used"
    )

    def _cache_key_data(self) -> dict[str, Any]:
        return {"user_id": self.user_id}

    def get_embedding_numpy(self) -> Optional[np.ndarray]:
        """Return user embedding as numpy array if available."""
        if self.embedding is None:
            return None
        return np.array(self.embedding, dtype=np.float32)

    def reset_profile(self) -> None:
        """Wipe all personalization data — full privacy reset."""
        self.user_id = str(uuid4())
        self.embedding = None
        self.embedding_dimension = None
        self.category_engagement.clear()
        self.entity_affinity.clear()
        self.interaction_count = 0
        self.history_article_ids.clear()
        self.suppressed_article_ids.clear()
        self.interest_segment = None
        self.epsilon_spent = 0.0

    model_config = {"arbitrary_types_allowed": True}


# ──────────────────────────────────────────────────────────────────
# Pipeline Intermediaries
# ──────────────────────────────────────────────────────────────────

class CandidateSource(str, Enum):
    ANN = "ann"
    POPULARITY = "popularity"
    EDITORIAL = "editorial"


class Candidate(BaseModel):
    """A candidate article produced by retrieval (Stage 1)."""

    article_id: str
    source: CandidateSource
    retrieval_score: float = Field(..., description="Raw score from retriever")
    article: Optional[EnrichedArticle] = None

    @property
    def source_str(self) -> str:
        return self.source.value


class ScoredCandidate(BaseModel):
    """A candidate with ranking scores from multiple stages."""

    article_id: str
    source: CandidateSource
    retrieval_score: float
    stage2_score: Optional[float] = None
    stage3_score: Optional[float] = None
    final_score: Optional[float] = None
    features: Optional[dict[str, float]] = None
    article: Optional[EnrichedArticle] = None
    selected_position: Optional[int] = None
    diversity_penalty: Optional[float] = None

    @property
    def best_score(self) -> float:
        """Return the most refined score available."""
        return (
            self.final_score
            or self.stage3_score
            or self.stage2_score
            or self.retrieval_score
        )


# ──────────────────────────────────────────────────────────────────
# API Request / Response Models
# ──────────────────────────────────────────────────────────────────

class RecommendationRequest(BaseModel):
    """API request for personalized recommendations."""

    user_id: str = Field(..., description="User identifier (UUID)")
    num_results: int = Field(default=10, ge=1, le=50)
    category_filter: Optional[list[str]] = None
    exclude_article_ids: Optional[list[str]] = None
    debug: bool = Field(
        default=False,
        description="Include full pipeline trace in response",
    )

    @property
    def num_recommendations(self) -> int:
        return self.num_results


class PipelineDebugInfo(BaseModel):
    """Debug trace of the recommendation pipeline."""

    total_candidates_retrieved: int = 0
    retrieval_sources: dict[str, int] = Field(default_factory=dict)
    stage_timings: Optional[dict[str, float]] = Field(default_factory=dict)
    stage2_input_count: int = 0
    stage3_input_count: int = 0
    stage4_input_count: int = 0
    final_output_count: int = 0
    cache_hits: dict[str, int] = Field(default_factory=dict)
    cache_stats: Optional[dict] = None
    diversity_constraints_applied: list[str] = Field(default_factory=list)
    dedup_removed: int = 0


class RecommendedArticle(BaseModel):
    """A single recommended article in the response."""

    article_id: str
    title: str
    abstract: Optional[str] = None
    category: str
    publisher: Optional[str] = None
    score: float
    rank: int = 0
    position: Optional[int] = None
    source: str  # ann | popularity | editorial
    topics: Optional[list[str]] = None
    one_line_summary: Optional[str] = None
    explanation: Optional[str] = None


class RecommendationResponse(BaseModel):
    """API response with ranked recommendations."""

    request_id: str = Field(default_factory=lambda: str(uuid4()))
    user_id: str
    articles: list[RecommendedArticle]
    served_at: datetime = Field(default_factory=datetime.utcnow)
    total_latency_ms: float
    debug: Optional[PipelineDebugInfo] = None
    debug_info: Optional[PipelineDebugInfo] = None


class SearchRequest(BaseModel):
    """API request for semantic article search."""

    query: str = Field(..., min_length=1, max_length=500)
    num_results: int = Field(default=10, ge=1, le=50)
    category_filter: Optional[list[str]] = None
    debug: bool = False

    @property
    def k(self) -> int:
        return self.num_results


class SimilarArticlesRequest(BaseModel):
    """API request for 'more like this' recommendations."""

    article_id: str
    num_results: int = Field(default=10, ge=1, le=50)
    debug: bool = False

    @property
    def k(self) -> int:
        return self.num_results


class HealthResponse(BaseModel):
    """Service health check response."""

    status: str = "healthy"
    version: str = "0.1.0"
    uptime_seconds: Optional[float] = None
    cache_stats: dict[str, Any] = Field(default_factory=dict)
    components: Optional[dict[str, str]] = None
    index_size: Optional[int] = None
    total_articles: Optional[int] = None
