"""
Ingestion pipeline orchestrator.

Chains all content understanding stages together to transform raw articles
into fully enriched articles ready for indexing and ranking. Processes
articles through NER, embedding, topic classification, deduplication,
LLM enrichment, and quality scoring.

Concurrency design (asyncio):
  - NER + Embedding + Topic classification run in parallel (independent)
  - Entity linking runs after NER (needs entity results)
  - LLM enrichment runs after NER (uses entity context)
  - Quality scoring runs last (uses all upstream signals)
  - Dedup runs on the full corpus after individual processing

Supports both single-article and batch processing modes with per-stage
latency tracking.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from data.schema import Article, ArticleEmbeddings, EnrichedArticle
from ingestion.dedup_detector import DedupDetector
from ingestion.embedder import Embedder
from ingestion.entity_linker import EntityLinker
from ingestion.llm_enricher import LLMEnricher
from ingestion.ner_extractor import NERExtractor
from ingestion.quality_scorer import QualityScorer, QualityWeights
from ingestion.topic_classifier import TopicClassifier

logger = logging.getLogger(__name__)


@dataclass
class PipelineStageLatency:
    """Track latency for a single pipeline stage."""

    stage_name: str
    latency_ms: float = 0.0
    items_processed: int = 0
    errors: int = 0

    @property
    def avg_latency_ms(self) -> float:
        if self.items_processed == 0:
            return 0.0
        return self.latency_ms / self.items_processed


@dataclass
class PipelineMetrics:
    """Aggregate metrics for the entire ingestion pipeline."""

    total_articles: int = 0
    fully_enriched: int = 0
    partially_enriched: int = 0
    failed: int = 0
    total_latency_ms: float = 0.0
    stage_latencies: dict[str, PipelineStageLatency] = field(default_factory=dict)

    def add_stage(self, name: str, latency_ms: float, items: int = 1, errors: int = 0) -> None:
        if name not in self.stage_latencies:
            self.stage_latencies[name] = PipelineStageLatency(stage_name=name)
        stage = self.stage_latencies[name]
        stage.latency_ms += latency_ms
        stage.items_processed += items
        stage.errors += errors

    def summary(self) -> dict:
        return {
            "total_articles": self.total_articles,
            "fully_enriched": self.fully_enriched,
            "partially_enriched": self.partially_enriched,
            "failed": self.failed,
            "total_latency_ms": round(self.total_latency_ms, 0),
            "stages": {
                name: {
                    "total_ms": round(s.latency_ms, 0),
                    "avg_ms": round(s.avg_latency_ms, 1),
                    "items": s.items_processed,
                    "errors": s.errors,
                }
                for name, s in self.stage_latencies.items()
            },
        }


@dataclass
class PipelineConfig:
    """Configuration for the ingestion pipeline.

    Controls which stages are enabled, allowing ablation studies
    and fast-mode ingestion.
    """

    enable_ner: bool = True
    enable_entity_linking: bool = True
    enable_embedding: bool = True
    enable_topic_classification: bool = True
    enable_llm_enrichment: bool = True
    enable_quality_scoring: bool = True
    enable_dedup: bool = True

    # Processing
    max_concurrent_stages: int = 3
    batch_size: int = 64

    # Stage-specific
    ner_confidence_threshold: float = 0.7
    entity_link_confidence_threshold: float = 0.7
    topic_confidence_threshold: float = 0.3
    skip_llm_enrichment: bool = False  # Fast mode: skip LLM calls

    def disabled_stages(self) -> list[str]:
        """List stages that are disabled (for ablation logging)."""
        disabled = []
        if not self.enable_ner:
            disabled.append("ner")
        if not self.enable_entity_linking:
            disabled.append("entity_linking")
        if not self.enable_embedding:
            disabled.append("embedding")
        if not self.enable_topic_classification:
            disabled.append("topic")
        if not self.enable_llm_enrichment:
            disabled.append("llm")
        if not self.enable_quality_scoring:
            disabled.append("quality")
        if not self.enable_dedup:
            disabled.append("dedup")
        return disabled


class IngestionPipeline:
    """Orchestrate the full content understanding pipeline.

    Chains NER → Entity Linking → Embedding → Topic Classification →
    LLM Enrichment → Quality Scoring → Dedup into a coherent pipeline.

    Parallel stages are run concurrently using asyncio + thread pool
    (since HuggingFace models release the GIL during inference).

    Args:
        config: Pipeline configuration.
        ner_extractor: NER model instance.
        entity_linker: Entity linking instance.
        embedder: Embedding model instance.
        topic_classifier: Topic classification model instance.
        llm_enricher: LLM enrichment instance.
        quality_scorer: Quality scoring instance.
        dedup_detector: Near-duplicate detection instance.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        ner_extractor: Optional[NERExtractor] = None,
        entity_linker: Optional[EntityLinker] = None,
        embedder: Optional[Embedder] = None,
        topic_classifier: Optional[TopicClassifier] = None,
        llm_enricher: Optional[LLMEnricher] = None,
        quality_scorer: Optional[QualityScorer] = None,
        dedup_detector: Optional[DedupDetector] = None,
    ):
        self.config = config or PipelineConfig()
        self.metrics = PipelineMetrics()
        self._executor = ThreadPoolExecutor(
            max_workers=self.config.max_concurrent_stages
        )

        # Initialize components with defaults if not provided
        self.ner = ner_extractor or NERExtractor(
            confidence_threshold=self.config.ner_confidence_threshold
        )
        self.entity_linker = entity_linker or EntityLinker(
            confidence_threshold=self.config.entity_link_confidence_threshold
        )
        self.embedder = embedder or Embedder()
        self.topic_classifier = topic_classifier or TopicClassifier(
            confidence_threshold=self.config.topic_confidence_threshold
        )
        self.llm_enricher = llm_enricher or LLMEnricher(
            skip_enrichment=self.config.skip_llm_enrichment
        )
        self.quality_scorer = quality_scorer or QualityScorer()
        self.dedup = dedup_detector or DedupDetector()

        if self.config.disabled_stages():
            logger.info(
                f"Pipeline stages disabled: {self.config.disabled_stages()}"
            )

    async def process_article(self, article: Article) -> EnrichedArticle:
        """Process a single article through the full pipeline.

        Runs independent stages in parallel for speed.

        Args:
            article: Raw article to process.

        Returns:
            EnrichedArticle with all enrichment signals.
        """
        start = time.perf_counter()
        stages_completed: list[str] = []

        # ── Phase 1: Parallel independent stages ──
        # NER, Embedding, and Topic Classification can run concurrently
        loop = asyncio.get_event_loop()

        tasks: dict[str, asyncio.Task] = {}

        if self.config.enable_ner:
            tasks["ner"] = loop.run_in_executor(
                self._executor,
                self._run_ner,
                article,
            )

        if self.config.enable_embedding:
            tasks["embedding"] = loop.run_in_executor(
                self._executor,
                self._run_embedding,
                article,
            )

        if self.config.enable_topic_classification:
            tasks["topic"] = loop.run_in_executor(
                self._executor,
                self._run_topic,
                article,
            )

        # Await parallel stages
        results: dict[str, any] = {}
        for name, task in tasks.items():
            try:
                results[name] = await task
                stages_completed.append(name)
            except Exception as e:
                logger.error(f"Stage '{name}' failed for {article.article_id}: {e}")
                results[name] = None

        # Extract results
        entities = results.get("ner", []) or []
        embeddings = results.get("embedding")
        topic_scores = results.get("topic")

        # ── Phase 2: Entity Linking (depends on NER) ──
        if self.config.enable_entity_linking and entities:
            try:
                entity_start = time.perf_counter()
                entities = self.entity_linker.link_entities(
                    entities, context=article.full_text
                )
                entity_ms = (time.perf_counter() - entity_start) * 1000
                self.metrics.add_stage("entity_linking", entity_ms)
                stages_completed.append("entity_linking")
            except Exception as e:
                logger.error(f"Entity linking failed: {e}")

        # ── Phase 3: LLM Enrichment (depends on NER for entity context) ──
        llm_enrichment = None
        if self.config.enable_llm_enrichment:
            try:
                llm_start = time.perf_counter()
                llm_enrichment = await loop.run_in_executor(
                    self._executor,
                    self._run_llm_enrichment,
                    article,
                    entities,
                )
                llm_ms = (time.perf_counter() - llm_start) * 1000
                self.metrics.add_stage("llm", llm_ms)
                stages_completed.append("llm")
            except Exception as e:
                logger.error(f"LLM enrichment failed: {e}")

        # ── Phase 4: Quality Scoring (uses all prior signals) ──
        quality_score = None
        if self.config.enable_quality_scoring:
            try:
                qual_start = time.perf_counter()
                quality_score = self.quality_scorer.score(
                    article,
                    entities=entities if entities else None,
                    llm_enrichment=llm_enrichment,
                )
                qual_ms = (time.perf_counter() - qual_start) * 1000
                self.metrics.add_stage("quality", qual_ms)
                stages_completed.append("quality")
            except Exception as e:
                logger.error(f"Quality scoring failed: {e}")

        # ── Build EnrichedArticle ──
        total_ms = (time.perf_counter() - start) * 1000
        self.metrics.total_articles += 1

        enriched = EnrichedArticle(
            article=article,
            entities=entities,
            has_embeddings=embeddings is not None,
            embedding_model=(
                embeddings.model_name if embeddings else None
            ),
            topic_scores=topic_scores,
            llm_enrichment=llm_enrichment,
            quality_score=quality_score,
            pipeline_latency_ms=total_ms,
            pipeline_stages_completed=stages_completed,
        )

        if enriched.is_fully_enriched:
            self.metrics.fully_enriched += 1
        else:
            self.metrics.partially_enriched += 1

        logger.info(
            f"Processed {article.article_id}: "
            f"{len(stages_completed)}/{6} stages in {total_ms:.0f}ms"
        )

        return enriched, embeddings

    async def process_batch(
        self,
        articles: list[Article],
    ) -> tuple[list[EnrichedArticle], dict[str, ArticleEmbeddings]]:
        """Process a batch of articles through the pipeline.

        Uses batch-optimized methods where available (embeddings, NER)
        for better throughput.

        Args:
            articles: List of articles to process.

        Returns:
            Tuple of (enriched_articles, embeddings_map).
        """
        start = time.perf_counter()
        logger.info(f"Processing batch of {len(articles)} articles...")

        enriched_articles: list[EnrichedArticle] = []
        embeddings_map: dict[str, ArticleEmbeddings] = {}

        # Process each article through the pipeline
        for article in articles:
            try:
                enriched, emb = await self.process_article(article)
                enriched_articles.append(enriched)
                if emb is not None:
                    embeddings_map[article.article_id] = emb
            except Exception as e:
                logger.error(
                    f"Pipeline failed for article {article.article_id}: {e}"
                )
                self.metrics.failed += 1

        total_ms = (time.perf_counter() - start) * 1000
        self.metrics.total_latency_ms += total_ms

        logger.info(
            f"Batch complete: {len(enriched_articles)}/{len(articles)} articles "
            f"in {total_ms:.0f}ms "
            f"({total_ms / len(articles):.0f}ms/article)"
        )

        return enriched_articles, embeddings_map

    async def process_batch_optimized(
        self,
        articles: list[Article],
    ) -> tuple[list[EnrichedArticle], dict[str, ArticleEmbeddings]]:
        """Batch-optimized pipeline that uses bulk processing.

        Unlike process_batch (which processes articles individually),
        this method uses batch APIs for each stage, which is significantly
        faster for large batches due to GPU/CPU batching.

        Args:
            articles: List of articles to process.

        Returns:
            Tuple of (enriched_articles, embeddings_map).
        """
        start = time.perf_counter()
        logger.info(
            f"Processing optimized batch of {len(articles)} articles..."
        )

        loop = asyncio.get_event_loop()

        # ── Phase 1: Batch parallel stages ──
        ner_results: dict[str, list] = {}
        embeddings_list: list[ArticleEmbeddings] = []
        topic_results: dict[str, any] = {}

        # NER batch
        if self.config.enable_ner:
            ner_start = time.perf_counter()
            try:
                texts = [a.full_text for a in articles]
                batch_entities = await loop.run_in_executor(
                    self._executor,
                    self.ner.extract_batch,
                    texts,
                )
                for i, article in enumerate(articles):
                    ner_results[article.article_id] = batch_entities[i]
                ner_ms = (time.perf_counter() - ner_start) * 1000
                self.metrics.add_stage("ner", ner_ms, items=len(articles))
            except Exception as e:
                logger.error(f"Batch NER failed: {e}")

        # Embedding batch
        if self.config.enable_embedding:
            emb_start = time.perf_counter()
            try:
                embeddings_list = await loop.run_in_executor(
                    self._executor,
                    self.embedder.embed_articles_batch,
                    articles,
                )
                emb_ms = (time.perf_counter() - emb_start) * 1000
                self.metrics.add_stage("embedding", emb_ms, items=len(articles))
            except Exception as e:
                logger.error(f"Batch embedding failed: {e}")

        # Topic batch
        if self.config.enable_topic_classification:
            topic_start = time.perf_counter()
            try:
                topic_list = await loop.run_in_executor(
                    self._executor,
                    self.topic_classifier.classify_batch,
                    articles,
                )
                for ts in topic_list:
                    topic_results[ts.article_id] = ts
                topic_ms = (time.perf_counter() - topic_start) * 1000
                self.metrics.add_stage("topic", topic_ms, items=len(articles))
            except Exception as e:
                logger.error(f"Batch topic classification failed: {e}")

        # ── Phase 2: Entity Linking ──
        if self.config.enable_entity_linking:
            link_start = time.perf_counter()
            for article in articles:
                entities = ner_results.get(article.article_id, [])
                if entities:
                    try:
                        ner_results[article.article_id] = self.entity_linker.link_entities(
                            entities, context=article.full_text
                        )
                    except Exception as e:
                        logger.error(f"Entity linking failed for {article.article_id}: {e}")
            link_ms = (time.perf_counter() - link_start) * 1000
            self.metrics.add_stage("entity_linking", link_ms, items=len(articles))

        # ── Phase 3: LLM Enrichment (sequential due to model constraints) ──
        llm_results: dict[str, any] = {}
        if self.config.enable_llm_enrichment:
            llm_start = time.perf_counter()
            for article in articles:
                try:
                    entities = ner_results.get(article.article_id, [])
                    enrichment = self.llm_enricher.enrich(article, entities=entities)
                    llm_results[article.article_id] = enrichment
                except Exception as e:
                    logger.error(f"LLM enrichment failed for {article.article_id}: {e}")
            llm_ms = (time.perf_counter() - llm_start) * 1000
            self.metrics.add_stage("llm", llm_ms, items=len(articles))

        # ── Phase 4: Quality Scoring ──
        quality_results: dict[str, any] = {}
        if self.config.enable_quality_scoring:
            qual_start = time.perf_counter()
            try:
                quality_list = self.quality_scorer.score_batch(
                    articles,
                    entities_map=ner_results if ner_results else None,
                    llm_map=llm_results if llm_results else None,
                )
                for qs in quality_list:
                    quality_results[qs.article_id] = qs
            except Exception as e:
                logger.error(f"Batch quality scoring failed: {e}")
            qual_ms = (time.perf_counter() - qual_start) * 1000
            self.metrics.add_stage("quality", qual_ms, items=len(articles))

        # ── Build embeddings map ──
        embeddings_map: dict[str, ArticleEmbeddings] = {}
        for emb in embeddings_list:
            embeddings_map[emb.article_id] = emb

        # ── Build EnrichedArticle objects ──
        enriched_articles: list[EnrichedArticle] = []
        total_ms = (time.perf_counter() - start) * 1000

        for article in articles:
            aid = article.article_id
            stages = []
            if aid in ner_results:
                stages.append("ner")
            if aid in embeddings_map:
                stages.extend(["embedding"])
            if aid in topic_results:
                stages.append("topic")
            if aid in llm_results:
                stages.append("llm")
            if aid in quality_results:
                stages.append("quality")

            enriched = EnrichedArticle(
                article=article,
                entities=ner_results.get(aid, []),
                has_embeddings=aid in embeddings_map,
                embedding_model=(
                    embeddings_map[aid].model_name if aid in embeddings_map else None
                ),
                topic_scores=topic_results.get(aid),
                llm_enrichment=llm_results.get(aid),
                quality_score=quality_results.get(aid),
                pipeline_latency_ms=total_ms / len(articles),
                pipeline_stages_completed=stages,
            )

            enriched_articles.append(enriched)
            self.metrics.total_articles += 1
            if enriched.is_fully_enriched:
                self.metrics.fully_enriched += 1
            else:
                self.metrics.partially_enriched += 1

        self.metrics.total_latency_ms += total_ms

        logger.info(
            f"Optimized batch complete: {len(enriched_articles)}/{len(articles)} articles "
            f"in {total_ms:.0f}ms ({total_ms / len(articles):.0f}ms/article)"
        )

        return enriched_articles, embeddings_map

    async def run_dedup(
        self,
        articles: dict[str, Article],
        embeddings_map: Optional[dict[str, np.ndarray]] = None,
    ) -> dict[str, any]:
        """Run near-duplicate detection on the full corpus.

        This is a corpus-level operation that should run after all
        individual articles have been processed.

        Args:
            articles: Full article corpus (article_id → Article).
            embeddings_map: article_id → embedding vector for semantic verification.

        Returns:
            article_id → DedupResult mapping.
        """
        if not self.config.enable_dedup:
            return {}

        start = time.perf_counter()
        logger.info(f"Running deduplication on {len(articles)} articles...")

        loop = asyncio.get_event_loop()

        # Build MinHash index
        await loop.run_in_executor(
            self._executor,
            self.dedup.build_index,
            articles,
        )

        # Find all duplicates
        dedup_results = await loop.run_in_executor(
            self._executor,
            self.dedup.find_all_duplicates,
            embeddings_map,
        )

        dedup_ms = (time.perf_counter() - start) * 1000
        self.metrics.add_stage("dedup", dedup_ms, items=len(articles))

        logger.info(
            f"Dedup complete in {dedup_ms:.0f}ms: "
            f"{self.dedup.stats.duplicate_clusters} duplicate clusters found"
        )

        return dedup_results

    # ── Private stage runners ──

    def _run_ner(self, article: Article) -> list:
        """Run NER extraction on a single article."""
        start = time.perf_counter()
        entities = self.ner.extract_from_article_parts(
            article.title, article.abstract
        )
        latency_ms = (time.perf_counter() - start) * 1000
        self.metrics.add_stage("ner", latency_ms)
        return entities

    def _run_embedding(self, article: Article) -> ArticleEmbeddings:
        """Run embedding generation on a single article."""
        start = time.perf_counter()
        embeddings = self.embedder.embed_article(article)
        latency_ms = (time.perf_counter() - start) * 1000
        self.metrics.add_stage("embedding", latency_ms)
        return embeddings

    def _run_topic(self, article: Article):
        """Run topic classification on a single article."""
        start = time.perf_counter()
        topic_scores = self.topic_classifier.classify_article(article)
        latency_ms = (time.perf_counter() - start) * 1000
        self.metrics.add_stage("topic", latency_ms)
        return topic_scores

    def _run_llm_enrichment(self, article: Article, entities: list) -> any:
        """Run LLM enrichment on a single article."""
        return self.llm_enricher.enrich(article, entities=entities)

    def get_metrics(self) -> dict:
        """Return current pipeline metrics."""
        return self.metrics.summary()

    def get_component_stats(self) -> dict:
        """Return stats from all pipeline components."""
        return {
            "ner": self.ner.stats,
            "entity_linker": self.entity_linker.get_metrics(),
            "embedder": self.embedder.stats,
            "topic_classifier": self.topic_classifier.stats,
            "llm_enricher": self.llm_enricher.stats,
            "quality_scorer": self.quality_scorer.stats,
            "dedup": self.dedup.get_stats_dict(),
        }


def create_pipeline(
    skip_llm: bool = False,
    skip_heavy_models: bool = False,
    device: str = "cpu",
) -> IngestionPipeline:
    """Factory function to create a configured pipeline.

    Args:
        skip_llm: Skip LLM enrichment (fast mode).
        skip_heavy_models: Skip topic classifier and cross-encoder
                          (useful for testing).
        device: Device for ML models.

    Returns:
        Configured IngestionPipeline.
    """
    config = PipelineConfig(
        skip_llm_enrichment=skip_llm,
        enable_topic_classification=not skip_heavy_models,
        enable_llm_enrichment=not skip_llm,
    )

    ner = NERExtractor(device=device)
    entity_linker = EntityLinker()
    embedder = Embedder(device=device)
    topic_classifier = TopicClassifier(device=device) if not skip_heavy_models else None
    llm_enricher = LLMEnricher(skip_enrichment=skip_llm, device=device)
    quality_scorer = QualityScorer()
    dedup = DedupDetector()

    return IngestionPipeline(
        config=config,
        ner_extractor=ner,
        entity_linker=entity_linker,
        embedder=embedder,
        topic_classifier=topic_classifier,
        llm_enricher=llm_enricher,
        quality_scorer=quality_scorer,
        dedup_detector=dedup,
    )
