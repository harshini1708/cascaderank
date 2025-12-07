"""
LLM-based article enrichment.

Generates structured annotations per article using either a local model
(TinyLlama) or OpenAI's API. This is the SLOWEST ingestion stage (~200-500ms
per article) and runs asynchronously during ingestion, never in the serving path.

Per-article enrichment outputs:
  1. Extractive key phrases (5-10)
  2. Reading level estimate (casual/intermediate/advanced)
  3. Sentiment signal (positive/negative/neutral/mixed toward main entities)
  4. One-line summary (notification-style, suitable for push alerts)

Design decisions:
  - Swappable backend via config: local TinyLlama for dev, OpenAI for quality.
  - Structured JSON output via constrained prompting.
  - Retry logic with exponential backoff via tenacity.
  - skip_enrichment flag for fast ingestion mode.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

from data.schema import Article, LLMEnrichment, LinkedEntity, SentimentLabel

logger = logging.getLogger(__name__)

# Prompt template for structured article enrichment
ENRICHMENT_PROMPT = """Analyze the following news article and provide a structured JSON response.

Title: {title}
Abstract: {abstract}
Category: {category}
Entities: {entities}

Provide the following in valid JSON format:
{{
  "key_phrases": ["phrase1", "phrase2", ...],  // 5-10 extractive key phrases
  "reading_level": "casual|intermediate|advanced",
  "sentiment": "positive|negative|neutral|mixed",
  "entity_sentiments": {{"entity_name": "positive|negative|neutral", ...}},
  "one_line_summary": "A single sentence notification-style summary",
  "quality_score": 0.0  // 0-1 content quality assessment
}}

Rules:
- key_phrases: Extract 5-10 important phrases from the text
- reading_level: "casual" for simple language, "intermediate" for standard news, "advanced" for technical/academic
- sentiment: Overall sentiment toward the main topic/entities
- entity_sentiments: Sentiment for each major entity mentioned (crucial for stock/finance articles)
- one_line_summary: One concise sentence suitable for a phone notification
- quality_score: Rate content quality from 0 (low) to 1 (high) based on depth, sourcing, and informativeness

JSON response:"""


class LLMEnricher:
    """LLM-based article enrichment with swappable backends.

    Supports two backends:
      - 'local': Uses TinyLlama via HuggingFace transformers (no API key needed)
      - 'openai': Uses OpenAI gpt-4o-mini (requires API key)

    Results are Pydantic-validated and include latency tracking.

    Args:
        backend: 'local' or 'openai'.
        local_model_name: HuggingFace model for local backend.
        openai_model: OpenAI model name.
        openai_api_key: API key for OpenAI.
        max_tokens: Maximum generation tokens.
        temperature: Sampling temperature.
        retry_max_attempts: Max retries on failure.
        retry_base_delay: Base delay for exponential backoff (seconds).
        skip_enrichment: If True, return a minimal enrichment without LLM calls.
        device: Device for local model ('cpu', 'cuda', 'mps').
    """

    def __init__(
        self,
        backend: str = "local",
        local_model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        openai_model: str = "gpt-4o-mini",
        openai_api_key: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.3,
        retry_max_attempts: int = 3,
        retry_base_delay: float = 1.0,
        skip_enrichment: bool = False,
        device: str = "cpu",
    ):
        self.backend = backend
        self.local_model_name = local_model_name
        self.openai_model = openai_model
        self.openai_api_key = openai_api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.retry_max_attempts = retry_max_attempts
        self.retry_base_delay = retry_base_delay
        self.skip_enrichment = skip_enrichment
        self.device = device

        self._local_pipeline = None
        self._openai_client = None
        self._load_time_ms: float = 0
        self._total_enriched: int = 0
        self._total_latency_ms: float = 0
        self._failed_count: int = 0

    def _ensure_local_loaded(self) -> None:
        """Lazy-load the local LLM pipeline."""
        if self._local_pipeline is not None:
            return

        logger.info(f"Loading local LLM: {self.local_model_name}")
        start = time.perf_counter()

        from transformers import pipeline

        self._local_pipeline = pipeline(
            "text-generation",
            model=self.local_model_name,
            device=self.device if self.device != "cpu" else -1,
            torch_dtype="auto",
        )

        self._load_time_ms = (time.perf_counter() - start) * 1000
        logger.info(f"Local LLM loaded in {self._load_time_ms:.0f}ms")

    def _ensure_openai_loaded(self) -> None:
        """Lazy-load the OpenAI client."""
        if self._openai_client is not None:
            return

        if not self.openai_api_key:
            raise ValueError(
                "OpenAI API key required for 'openai' backend. "
                "Set LLM_OPENAI_API_KEY environment variable."
            )

        logger.info("Initializing OpenAI client")
        import openai

        self._openai_client = openai.OpenAI(api_key=self.openai_api_key)

    def enrich(
        self,
        article: Article,
        entities: Optional[list[LinkedEntity]] = None,
    ) -> LLMEnrichment:
        """Enrich a single article with LLM-generated annotations.

        Args:
            article: Article to enrich.
            entities: Pre-extracted entities for context.

        Returns:
            LLMEnrichment with structured annotations.
        """
        if self.skip_enrichment:
            return self._minimal_enrichment(article)

        start = time.perf_counter()

        # Build prompt
        entity_str = ", ".join(
            [f"{e.text} ({e.entity_type.value})" for e in (entities or [])]
        ) or "None detected"

        prompt = ENRICHMENT_PROMPT.format(
            title=article.title,
            abstract=article.abstract or "No abstract available",
            category=article.category,
            entities=entity_str,
        )

        # Call LLM with retry
        raw_response = self._call_with_retry(prompt)
        latency_ms = (time.perf_counter() - start) * 1000

        # Parse response
        enrichment = self._parse_response(
            raw_response, article.article_id, latency_ms
        )

        self._total_enriched += 1
        self._total_latency_ms += latency_ms

        return enrichment

    def enrich_batch(
        self,
        articles: list[Article],
        entities_map: Optional[dict[str, list[LinkedEntity]]] = None,
    ) -> list[LLMEnrichment]:
        """Enrich multiple articles sequentially.

        LLM calls are inherently sequential (for local models) or
        rate-limited (for API models), so batch = sequential processing
        with shared model state.

        Args:
            articles: List of articles to enrich.
            entities_map: article_id → entities for context.

        Returns:
            List of LLMEnrichment objects (same order as input).
        """
        start = time.perf_counter()
        results: list[LLMEnrichment] = []

        for article in articles:
            entities = (
                entities_map.get(article.article_id) if entities_map else None
            )
            result = self.enrich(article, entities=entities)
            results.append(result)

        total_ms = (time.perf_counter() - start) * 1000
        logger.info(
            f"Batch enriched {len(articles)} articles in {total_ms:.0f}ms "
            f"({total_ms / len(articles):.0f}ms/article, "
            f"{self._failed_count} failures)"
        )

        return results

    def _call_with_retry(self, prompt: str) -> str:
        """Call the LLM with exponential backoff retry logic."""
        last_error: Optional[Exception] = None

        for attempt in range(self.retry_max_attempts):
            try:
                if self.backend == "local":
                    return self._call_local(prompt)
                elif self.backend == "openai":
                    return self._call_openai(prompt)
                else:
                    raise ValueError(f"Unknown backend: {self.backend}")
            except Exception as e:
                last_error = e
                delay = self.retry_base_delay * (2 ** attempt)
                logger.warning(
                    f"LLM call attempt {attempt + 1}/{self.retry_max_attempts} "
                    f"failed: {e}. Retrying in {delay:.1f}s"
                )
                if attempt < self.retry_max_attempts - 1:
                    import time as time_module
                    time_module.sleep(delay)

        self._failed_count += 1
        logger.error(f"LLM call failed after {self.retry_max_attempts} attempts")
        return "{}"  # Return empty JSON on total failure

    def _call_local(self, prompt: str) -> str:
        """Call the local LLM (TinyLlama)."""
        self._ensure_local_loaded()
        assert self._local_pipeline is not None

        # Format as chat for TinyLlama
        messages = [
            {"role": "system", "content": "You are a news analysis assistant. Always respond in valid JSON."},
            {"role": "user", "content": prompt},
        ]

        # Try chat template format
        try:
            result = self._local_pipeline(
                messages,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=True,
                return_full_text=False,
            )
            return result[0]["generated_text"]
        except Exception:
            # Fallback: plain text generation
            result = self._local_pipeline(
                prompt,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=True,
                return_full_text=False,
            )
            return result[0]["generated_text"]

    def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API."""
        self._ensure_openai_loaded()
        assert self._openai_client is not None

        response = self._openai_client.chat.completions.create(
            model=self.openai_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a news analysis assistant. Always respond in valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            response_format={"type": "json_object"},
        )

        return response.choices[0].message.content or "{}"

    def _parse_response(
        self,
        raw_response: str,
        article_id: str,
        latency_ms: float,
    ) -> LLMEnrichment:
        """Parse LLM response into structured LLMEnrichment.

        Handles malformed JSON gracefully by extracting what's available
        and filling defaults for missing fields.
        """
        parsed = self._extract_json(raw_response)

        # Extract fields with safe defaults
        key_phrases = parsed.get("key_phrases", [])
        if not isinstance(key_phrases, list):
            key_phrases = []
        key_phrases = [str(p) for p in key_phrases[:10]]  # Cap at 10

        reading_level = parsed.get("reading_level", "intermediate")
        if reading_level not in ("casual", "intermediate", "advanced"):
            reading_level = "intermediate"

        sentiment_str = parsed.get("sentiment", "neutral")
        sentiment = self._parse_sentiment(sentiment_str)

        entity_sentiments_raw = parsed.get("entity_sentiments", {})
        entity_sentiments = None
        if isinstance(entity_sentiments_raw, dict) and entity_sentiments_raw:
            entity_sentiments = {
                k: self._parse_sentiment(v)
                for k, v in entity_sentiments_raw.items()
            }

        one_line_summary = parsed.get("one_line_summary", "")
        if not isinstance(one_line_summary, str):
            one_line_summary = ""

        quality_score = parsed.get("quality_score", 0.5)
        try:
            quality_score = float(quality_score)
            quality_score = max(0.0, min(1.0, quality_score))
        except (ValueError, TypeError):
            quality_score = 0.5

        return LLMEnrichment(
            article_id=article_id,
            key_phrases=key_phrases or ["no key phrases extracted"],
            reading_level=reading_level,
            sentiment=sentiment,
            entity_sentiments=entity_sentiments,
            one_line_summary=one_line_summary or "Summary unavailable",
            llm_quality_score=quality_score,
            backend_used=self.backend,
            latency_ms=latency_ms,
        )

    def _minimal_enrichment(self, article: Article) -> LLMEnrichment:
        """Generate minimal enrichment without LLM calls.

        Used when skip_enrichment=True for fast ingestion mode.
        Extracts key phrases from title/abstract using simple heuristics.
        """
        # Simple key phrase extraction: words > 4 chars from title
        words = article.title.split()
        key_phrases = [w.strip(".,!?:;\"'") for w in words if len(w) > 4][:5]

        return LLMEnrichment(
            article_id=article.article_id,
            key_phrases=key_phrases or [article.category],
            reading_level="intermediate",
            sentiment=SentimentLabel.NEUTRAL,
            entity_sentiments=None,
            one_line_summary=article.title,
            llm_quality_score=0.5,
            backend_used="skip",
            latency_ms=0.0,
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        """Extract JSON from potentially messy LLM output.

        Tries multiple strategies:
        1. Direct JSON parse
        2. Find JSON block between braces
        3. Return empty dict on failure
        """
        text = text.strip()

        # Strategy 1: Direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Strategy 2: Find JSON block
        start_idx = text.find("{")
        end_idx = text.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                return json.loads(text[start_idx : end_idx + 1])
            except json.JSONDecodeError:
                pass

        # Strategy 3: Give up
        logger.warning("Could not parse LLM response as JSON")
        return {}

    @staticmethod
    def _parse_sentiment(value: str) -> SentimentLabel:
        """Parse a sentiment string to SentimentLabel enum."""
        value_lower = str(value).lower().strip()
        mapping = {
            "positive": SentimentLabel.POSITIVE,
            "negative": SentimentLabel.NEGATIVE,
            "neutral": SentimentLabel.NEUTRAL,
            "mixed": SentimentLabel.MIXED,
        }
        return mapping.get(value_lower, SentimentLabel.NEUTRAL)

    @property
    def stats(self) -> dict:
        """Return enricher statistics."""
        return {
            "backend": self.backend,
            "model": (
                self.local_model_name
                if self.backend == "local"
                else self.openai_model
            ),
            "skip_enrichment": self.skip_enrichment,
            "total_enriched": self._total_enriched,
            "failed_count": self._failed_count,
            "avg_latency_ms": (
                round(self._total_latency_ms / self._total_enriched, 1)
                if self._total_enriched > 0
                else 0
            ),
            "load_time_ms": self._load_time_ms,
            "is_loaded": (
                self._local_pipeline is not None
                or self._openai_client is not None
            ),
        }
