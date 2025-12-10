"""
LLM Reranker — Stage 3 of the ranking pipeline.

Uses LLM as a listwise cross-encoder to rerank the top ~100 candidates
from Stage 2 to produce ~20 final candidates. This is the highest-quality
but slowest ranking stage (~200ms budget).

Two modes:
  1. Cross-encoder: Score each (query, doc) pair independently
  2. Listwise: Present top-N articles at once, ask LLM to reorder

The listwise approach is inspired by:
  - RankGPT (Sun et al., 2023)
  - Is ChatGPT Good at Search? (Qin et al., 2023)
"""

from __future__ import annotations

import json
import logging
import time
from typing import Optional

from data.schema import ScoredCandidate, UserProfile

logger = logging.getLogger(__name__)

LISTWISE_PROMPT = """You are ranking news articles for a reader.

Reader profile:
- Preferred categories: {preferred_categories}
- Recently read topics: {recent_topics}

Below are {n} news article candidates. Rank them from most to least relevant for this reader.
Consider: relevance to interests, quality, freshness, and diversity.

Articles:
{articles}

Return a JSON array of article IDs ordered from most to least relevant:
["best_id", "second_id", ...]

JSON response:"""


class LLMReranker:
    """LLM-based reranking (Stage 3).

    Takes the top ~100 candidates from Stage 2 and applies LLM-based
    reranking in groups to produce the final ~20 candidates.

    Strategy: sliding window listwise reranking.
    Process top candidates in groups of 10, rerank each group,
    promote the top articles.

    Args:
        backend: LLM backend ('local' or 'openai').
        model_name: Model identifier.
        openai_api_key: API key for OpenAI backend.
        window_size: Number of articles per reranking window.
        output_k: Number of final candidates to return.
        max_tokens: Max generation tokens per LLM call.
        temperature: Sampling temperature.
        skip_reranking: If True, pass through without LLM calls.
    """

    def __init__(
        self,
        backend: str = "local",
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        openai_api_key: Optional[str] = None,
        openai_model: str = "gpt-4o-mini",
        window_size: int = 10,
        output_k: int = 20,
        max_tokens: int = 256,
        temperature: float = 0.1,
        skip_reranking: bool = False,
    ):
        self.backend = backend
        self.model_name = model_name
        self.openai_api_key = openai_api_key
        self.openai_model = openai_model
        self.window_size = window_size
        self.output_k = output_k
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.skip_reranking = skip_reranking

        self._pipeline = None
        self._openai_client = None
        self._total_reranked: int = 0
        self._total_latency_ms: float = 0

    def rerank(
        self,
        candidates: list[ScoredCandidate],
        user_profile: UserProfile,
        article_texts: Optional[dict[str, str]] = None,
        k: Optional[int] = None,
    ) -> list[ScoredCandidate]:
        """Rerank candidates using LLM.

        Args:
            candidates: Stage 2 scored candidates.
            user_profile: User profile for personalizing prompts.
            article_texts: article_id → short description for context.
            k: Number of final candidates.

        Returns:
            Reranked list of ScoredCandidates with stage3_score.
        """
        k = k or self.output_k

        if self.skip_reranking:
            return self._passthrough(candidates, k)

        start = time.perf_counter()
        article_texts = article_texts or {}

        # Build user context
        preferred_cats = ", ".join(
            sorted(
                user_profile.category_engagement.keys(),
                key=lambda c: user_profile.category_engagement.get(c, 0),
                reverse=True,
            )[:5]
        ) or "general"

        recent_topics = ", ".join(
            list(user_profile.entity_affinity.keys())[:5]
        ) or "general topics"

        # Sliding window reranking
        promoted: list[ScoredCandidate] = []
        remaining = list(candidates)

        while len(promoted) < k and remaining:
            window = remaining[:self.window_size]
            remaining = remaining[self.window_size:]

            # Build article descriptions for the window
            articles_text = ""
            for i, cand in enumerate(window, 1):
                desc = article_texts.get(cand.article_id, cand.article_id)
                articles_text += f"{i}. [{cand.article_id}] {desc}\n"

            # Call LLM for reranking
            reranked_ids = self._call_llm_rerank(
                articles_text=articles_text,
                n=len(window),
                preferred_categories=preferred_cats,
                recent_topics=recent_topics,
            )

            # Apply reranked order
            id_to_cand = {c.article_id: c for c in window}
            for rank, aid in enumerate(reranked_ids):
                if aid in id_to_cand:
                    cand = id_to_cand[aid]
                    # Compute stage3 score: blend stage2 with LLM rank
                    stage3_score = self._compute_stage3_score(
                        cand.stage2_score or 0,
                        rank,
                        len(reranked_ids),
                    )
                    cand = ScoredCandidate(
                        article_id=cand.article_id,
                        source=cand.source,
                        retrieval_score=cand.retrieval_score,
                        stage2_score=cand.stage2_score,
                        stage3_score=stage3_score,
                        features=cand.features,
                        article=cand.article,
                    )
                    promoted.append(cand)

            # Add any candidates not in LLM response (fallback)
            for cand in window:
                if cand.article_id not in {c.article_id for c in promoted}:
                    promoted.append(cand)

        # Sort by stage3_score
        promoted.sort(key=lambda c: c.stage3_score or c.stage2_score or 0, reverse=True)

        latency_ms = (time.perf_counter() - start) * 1000
        self._total_reranked += 1
        self._total_latency_ms += latency_ms

        logger.info(
            f"LLM reranking: {len(candidates)} → {min(k, len(promoted))} "
            f"in {latency_ms:.0f}ms"
        )

        return promoted[:k]

    def _passthrough(
        self, candidates: list[ScoredCandidate], k: int
    ) -> list[ScoredCandidate]:
        """Pass through without reranking (when skip_reranking=True)."""
        # Just copy stage2 scores to stage3
        result = []
        for cand in candidates[:k]:
            result.append(
                ScoredCandidate(
                    article_id=cand.article_id,
                    source=cand.source,
                    retrieval_score=cand.retrieval_score,
                    stage2_score=cand.stage2_score,
                    stage3_score=cand.stage2_score,
                    features=cand.features,
                    article=cand.article,
                )
            )
        return result

    def _call_llm_rerank(
        self,
        articles_text: str,
        n: int,
        preferred_categories: str,
        recent_topics: str,
    ) -> list[str]:
        """Call LLM for listwise reranking."""
        prompt = LISTWISE_PROMPT.format(
            n=n,
            articles=articles_text,
            preferred_categories=preferred_categories,
            recent_topics=recent_topics,
        )

        try:
            if self.backend == "openai" and self.openai_api_key:
                response = self._call_openai(prompt)
            else:
                response = self._call_local(prompt)

            return self._parse_ranking_response(response)
        except Exception as e:
            logger.warning(f"LLM reranking failed: {e}")
            return []

    def _call_local(self, prompt: str) -> str:
        """Call local LLM."""
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                "text-generation",
                model=self.model_name,
                torch_dtype="auto",
            )

        result = self._pipeline(
            prompt,
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
            do_sample=True,
            return_full_text=False,
        )
        return result[0]["generated_text"]

    def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API."""
        if self._openai_client is None:
            import openai

            self._openai_client = openai.OpenAI(api_key=self.openai_api_key)

        response = self._openai_client.chat.completions.create(
            model=self.openai_model,
            messages=[
                {"role": "system", "content": "You rank news articles. Respond only with a JSON array."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return response.choices[0].message.content or "[]"

    @staticmethod
    def _parse_ranking_response(response: str) -> list[str]:
        """Extract ordered article IDs from LLM response."""
        response = response.strip()
        try:
            # Try direct JSON parse
            result = json.loads(response)
            if isinstance(result, list):
                return [str(item) for item in result]
        except json.JSONDecodeError:
            pass

        # Try to find JSON array in text
        start = response.find("[")
        end = response.rfind("]")
        if start != -1 and end != -1:
            try:
                result = json.loads(response[start : end + 1])
                if isinstance(result, list):
                    return [str(item) for item in result]
            except json.JSONDecodeError:
                pass

        return []

    @staticmethod
    def _compute_stage3_score(
        stage2_score: float,
        llm_rank: int,
        total_in_window: int,
    ) -> float:
        """Blend Stage 2 score with LLM rank position.

        Score = 0.4 * stage2_normalized + 0.6 * llm_position_score
        """
        # LLM position: top position gets 1.0, last gets 0.0
        llm_position_score = 1.0 - (llm_rank / max(total_in_window - 1, 1))

        # Blend (LLM gets higher weight — it's the quality signal)
        return 0.4 * stage2_score + 0.6 * llm_position_score

    @property
    def stats(self) -> dict:
        return {
            "stage": "llm_reranker",
            "backend": self.backend,
            "skip_reranking": self.skip_reranking,
            "window_size": self.window_size,
            "output_k": self.output_k,
            "total_reranked": self._total_reranked,
            "avg_latency_ms": (
                round(self._total_latency_ms / self._total_reranked, 1)
                if self._total_reranked > 0
                else 0
            ),
        }
