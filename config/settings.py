"""
Application settings via pydantic-settings.

Every model name, cache TTL, index path, Redis URL, and pipeline parameter is
configurable through environment variables. Settings are loaded once at startup
and injected into components via dependency injection.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    DEV = "dev"
    STAGING = "staging"
    PRODUCTION = "production"


class EmbeddingModelConfig(BaseSettings):
    """Embedding model configuration."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = 384
    batch_size: int = 64
    normalize: bool = True
    max_seq_length: int = 256
    device: str = "cpu"  # "cpu" | "cuda" | "mps"

    model_config = SettingsConfigDict(env_prefix="EMBEDDING_")


class NERModelConfig(BaseSettings):
    """Named Entity Recognition model configuration."""

    model_name: str = "dslim/bert-base-NER"
    confidence_threshold: float = 0.7
    batch_size: int = 32
    device: str = "cpu"

    model_config = SettingsConfigDict(env_prefix="NER_")


class TopicModelConfig(BaseSettings):
    """Topic classification model configuration."""

    model_name: str = "facebook/bart-large-mnli"
    confidence_threshold: float = 0.3
    multi_label: bool = True
    candidate_labels: list[str] = Field(
        default=[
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
    )
    device: str = "cpu"

    model_config = SettingsConfigDict(env_prefix="TOPIC_")


class LLMConfig(BaseSettings):
    """LLM enrichment configuration."""

    backend: str = "local"  # "local" | "openai"
    local_model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    openai_model: str = "gpt-4o-mini"
    openai_api_key: Optional[str] = None
    max_tokens: int = 512
    temperature: float = 0.3
    retry_max_attempts: int = 3
    retry_base_delay: float = 1.0
    skip_enrichment: bool = False
    device: str = "cpu"

    model_config = SettingsConfigDict(env_prefix="LLM_")


class CrossEncoderConfig(BaseSettings):
    """Cross-encoder reranker configuration."""

    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    batch_size: int = 32
    device: str = "cpu"

    model_config = SettingsConfigDict(env_prefix="CROSSENCODER_")


class CacheConfig(BaseSettings):
    """Cache tier configuration."""

    # L1 — Edge/On-device cache (SQLite)
    l1_db_path: Path = Path("data/cache/l1_edge.db")
    l1_max_size_mb: int = 50
    l1_max_history: int = 200

    # L2 — Application in-process cache
    l2_max_size: int = 10_000
    l2_ttl_seconds: int = 300  # 5 minutes
    l2_hot_articles: int = 1000

    # L3 — Redis distributed cache
    redis_url: str = "redis://localhost:6379/0"
    redis_max_connections: int = 20
    l3_embedding_ttl: int = 86400  # 24 hours
    l3_recommendation_ttl: int = 3600  # 1 hour
    l3_popularity_ttl: int = 21600  # 6 hours
    l3_metadata_ttl: int = 172800  # 48 hours

    # L4 — Persistent store (FAISS + SQLite)
    l4_index_path: Path = Path("data/index/faiss.index")
    l4_feature_store_path: Path = Path("data/index/features.db")
    faiss_nlist: int = 256
    faiss_m_subquantizers: int = 32

    model_config = SettingsConfigDict(env_prefix="CACHE_")


class RankingConfig(BaseSettings):
    """Multi-stage ranking configuration."""

    # Stage 1: Candidate generation
    ann_candidates: int = 500
    popularity_candidates: int = 200
    editorial_candidates: int = 50
    total_candidates: int = 1000

    # Stage 2: Lightweight ranker
    stage2_output: int = 100
    lgbm_model_path: Path = Path("data/models/ranker.lgbm")
    lgbm_n_estimators: int = 200
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 31

    # Stage 3: LLM reranker
    stage3_output: int = 20
    reranker_strategy: str = "cross_encoder"  # "cross_encoder" | "listwise"

    # Stage 4: Diversity filter
    final_output: int = 10
    mmr_lambda: float = 0.7
    max_per_publisher: int = 2
    min_fresh_articles: int = 3
    freshness_hours: int = 4
    min_categories: int = 3

    model_config = SettingsConfigDict(env_prefix="RANKING_")


class PrivacyConfig(BaseSettings):
    """Privacy engine configuration."""

    epsilon: float = 1.0
    delta: float = 1e-5
    max_epsilon_per_session: float = 10.0
    noise_mechanism: str = "laplace"  # "laplace" | "gaussian"
    clip_norm: float = 1.0

    model_config = SettingsConfigDict(env_prefix="PRIVACY_")


class PersonalizationConfig(BaseSettings):
    """Personalization configuration."""

    # User embedding
    time_decay_lambda: float = 0.1
    max_history_articles: int = 200

    # Cold start (Bayesian)
    cold_start_decay_rate: float = 10.0  # α = 1 / (1 + n / rate)
    min_interactions_for_personalization: int = 5

    model_config = SettingsConfigDict(env_prefix="PERSONALIZATION_")


class DedupConfig(BaseSettings):
    """Deduplication configuration."""

    minhash_num_perm: int = 128
    lsh_threshold: float = 0.5
    semantic_threshold: float = 0.85
    ngram_size: int = 3

    model_config = SettingsConfigDict(env_prefix="DEDUP_")


class QualityConfig(BaseSettings):
    """Content quality scoring weights."""

    weight_length: float = 0.15
    weight_entity_density: float = 0.15
    weight_source_reputation: float = 0.20
    weight_has_abstract: float = 0.10
    weight_readability: float = 0.15
    weight_llm_quality: float = 0.25

    # Length normalization
    ideal_length_words: int = 500
    max_length_words: int = 2000

    model_config = SettingsConfigDict(env_prefix="QUALITY_")


class ServingConfig(BaseSettings):
    """API serving configuration."""

    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    log_level: str = "info"
    cors_origins: list[str] = ["*"]
    enable_debug_mode: bool = True

    model_config = SettingsConfigDict(env_prefix="SERVING_")


class AppSettings(BaseSettings):
    """Root application settings that aggregates all sub-configs."""

    env: Environment = Environment.DEV
    project_root: Path = Path(".")
    data_dir: Path = Path("data")
    mind_dataset_size: str = "small"  # "small" | "large"
    log_level: str = "INFO"
    random_seed: int = 42

    # Sub-configurations
    embedding: EmbeddingModelConfig = Field(default_factory=EmbeddingModelConfig)
    ner: NERModelConfig = Field(default_factory=NERModelConfig)
    topic: TopicModelConfig = Field(default_factory=TopicModelConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    cross_encoder: CrossEncoderConfig = Field(default_factory=CrossEncoderConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    ranking: RankingConfig = Field(default_factory=RankingConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    personalization: PersonalizationConfig = Field(default_factory=PersonalizationConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)

    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("data_dir", mode="before")
    @classmethod
    def resolve_data_dir(cls, v: str | Path) -> Path:
        return Path(v).resolve()


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Get cached application settings singleton."""
    return AppSettings()
