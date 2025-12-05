"""
Bi-encoder embedding generation.

Generates normalized embeddings for article title, abstract, and the combined
title+abstract concatenation using sentence-transformers models. Supports
batch processing with configurable batch size and GPU acceleration.

Multi-representation design:
  - Title embedding: for users who scan headlines
  - Abstract embedding: for users who read in depth
  - Combined embedding: the default retrieval representation

Also supports freshness-weighted embeddings where the vector is scaled by
a time-decay factor for recency-aware retrieval.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Optional

import numpy as np

from data.schema import Article, ArticleEmbeddings

logger = logging.getLogger(__name__)


class Embedder:
    """Generate article embeddings using sentence-transformers bi-encoders.

    Lazy-loads the model on first use to avoid startup overhead when
    embeddings are already cached.

    Args:
        model_name: HuggingFace model identifier.
        dimension: Expected embedding dimensionality (for validation).
        batch_size: Number of texts to encode in one call.
        normalize: Whether to L2-normalize embeddings.
        device: 'cpu', 'cuda', or 'mps'.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dimension: int = 384,
        batch_size: int = 64,
        normalize: bool = True,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.normalize = normalize
        self.device = device
        self._model = None
        self._load_time_ms: float = 0

    def _ensure_loaded(self) -> None:
        """Lazy-load the sentence-transformers model."""
        if self._model is not None:
            return

        logger.info(f"Loading embedding model: {self.model_name}")
        start = time.perf_counter()

        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            self.model_name,
            device=self.device,
        )

        self._load_time_ms = (time.perf_counter() - start) * 1000
        actual_dim = self._model.get_sentence_embedding_dimension()
        logger.info(
            f"Embedding model loaded in {self._load_time_ms:.0f}ms "
            f"(dim={actual_dim}, device={self.device})"
        )

        if actual_dim != self.dimension:
            logger.warning(
                f"Expected dimension {self.dimension}, got {actual_dim}. "
                f"Updating dimension."
            )
            self.dimension = actual_dim

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into embedding vectors.

        Args:
            texts: List of strings to encode.

        Returns:
            numpy array of shape (len(texts), dimension)
        """
        self._ensure_loaded()
        assert self._model is not None

        start = time.perf_counter()

        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
        )

        latency_ms = (time.perf_counter() - start) * 1000
        logger.debug(
            f"Encoded {len(texts)} texts in {latency_ms:.0f}ms "
            f"({latency_ms / len(texts):.1f}ms/text)"
        )

        return embeddings

    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text, returning a 1-D vector."""
        result = self.encode([text])
        return result[0]

    def embed_article(
        self,
        article: Article,
        publish_time: Optional[datetime] = None,
    ) -> ArticleEmbeddings:
        """Generate multi-representation embeddings for an article.

        Produces:
          - title_embedding: headline-only representation
          - abstract_embedding: abstract-only (if available)
          - combined_embedding: concatenated title + abstract

        Args:
            article: Article to embed.
            publish_time: Optional publish time for the embeddings record.

        Returns:
            ArticleEmbeddings with all representations.
        """
        # Collect texts to encode in one batch
        texts = [article.title]
        has_abstract = article.abstract is not None and len(article.abstract.strip()) > 0

        if has_abstract:
            texts.append(article.abstract)
            texts.append(article.full_text)
        else:
            # No abstract — combined = title
            texts.append(article.title)

        # Encode all in one batch
        embeddings = self.encode(texts)

        title_emb = embeddings[0].tolist()
        if has_abstract:
            abstract_emb = embeddings[1].tolist()
            combined_emb = embeddings[2].tolist()
        else:
            abstract_emb = None
            combined_emb = embeddings[1].tolist()

        return ArticleEmbeddings(
            article_id=article.article_id,
            title_embedding=title_emb,
            abstract_embedding=abstract_emb,
            combined_embedding=combined_emb,
            dimension=self.dimension,
            model_name=self.model_name,
            created_at=publish_time or datetime.utcnow(),
        )

    def embed_articles_batch(
        self,
        articles: list[Article],
    ) -> list[ArticleEmbeddings]:
        """Generate embeddings for multiple articles efficiently.

        Collects all texts, encodes in large batches, then distributes
        the results back to per-article embedding objects.

        Args:
            articles: List of articles to embed.

        Returns:
            List of ArticleEmbeddings (same order as input).
        """
        if not articles:
            return []

        start = time.perf_counter()

        # Collect all texts
        titles = [a.title for a in articles]
        abstracts = [a.abstract or "" for a in articles]
        combined = [a.full_text for a in articles]

        # Encode all in bulk
        title_embs = self.encode(titles)
        abstract_embs = self.encode(abstracts)
        combined_embs = self.encode(combined)

        # Build ArticleEmbeddings objects
        results: list[ArticleEmbeddings] = []
        for i, article in enumerate(articles):
            has_abstract = article.abstract is not None and len(article.abstract.strip()) > 0

            results.append(
                ArticleEmbeddings(
                    article_id=article.article_id,
                    title_embedding=title_embs[i].tolist(),
                    abstract_embedding=abstract_embs[i].tolist() if has_abstract else None,
                    combined_embedding=combined_embs[i].tolist(),
                    dimension=self.dimension,
                    model_name=self.model_name,
                    created_at=article.publish_time or datetime.utcnow(),
                )
            )

        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            f"Batch embedded {len(articles)} articles in {latency_ms:.0f}ms "
            f"({latency_ms / len(articles):.1f}ms/article)"
        )

        return results

    def compute_similarity(
        self, vec_a: np.ndarray, vec_b: np.ndarray
    ) -> float:
        """Compute cosine similarity between two vectors.

        Assumes vectors are already normalized (which they should be
        if normalize=True during encoding).
        """
        return float(np.dot(vec_a, vec_b))

    @property
    def stats(self) -> dict:
        return {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "batch_size": self.batch_size,
            "normalize": self.normalize,
            "device": self.device,
            "load_time_ms": self._load_time_ms,
            "is_loaded": self._model is not None,
        }
