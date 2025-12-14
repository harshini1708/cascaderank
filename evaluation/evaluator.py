"""
Evaluation Pipeline — end-to-end offline evaluation with ablation support.

Runs the full recommendation pipeline against chronologically split
MIND data and computes multi-dimensional metrics.

Supports ablation studies: disable individual components (NER, topics,
LLM enrichment, dedup, cold-start, etc.) and measure how each
contributes to the final metrics.

Output: JSON report with per-metric results, ablation comparisons,
and component-level analysis.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from data.schema import BehaviorRecord
from evaluation.metrics import MetricsAggregator
from evaluation.splitter import ChronologicalSplitter, DataSplit

logger = logging.getLogger(__name__)


@dataclass
class AblationConfig:
    """Configuration for a single ablation run."""

    name: str
    description: str
    enable_ner: bool = True
    enable_topics: bool = True
    enable_llm_enrichment: bool = True
    enable_dedup: bool = True
    enable_cold_start: bool = True
    enable_diversity_filter: bool = True
    enable_llm_reranker: bool = True
    enable_dp_noise: bool = True
    mmr_lambda: Optional[float] = None  # Override


DEFAULT_ABLATIONS = [
    AblationConfig(
        name="full_pipeline",
        description="Full pipeline with all components enabled",
    ),
    AblationConfig(
        name="no_ner",
        description="Without NER/entity features",
        enable_ner=False,
    ),
    AblationConfig(
        name="no_topics",
        description="Without topic classification features",
        enable_topics=False,
    ),
    AblationConfig(
        name="no_llm_enrichment",
        description="Without LLM article enrichment",
        enable_llm_enrichment=False,
    ),
    AblationConfig(
        name="no_dedup",
        description="Without near-duplicate detection",
        enable_dedup=False,
    ),
    AblationConfig(
        name="no_cold_start",
        description="Without Bayesian cold-start blending",
        enable_cold_start=False,
    ),
    AblationConfig(
        name="no_diversity",
        description="Without MMR diversity filtering",
        enable_diversity_filter=False,
    ),
    AblationConfig(
        name="no_llm_reranker",
        description="Without LLM Stage 3 reranking",
        enable_llm_reranker=False,
    ),
    AblationConfig(
        name="pure_relevance",
        description="MMR lambda=1.0 (no diversity trade-off)",
        mmr_lambda=1.0,
    ),
    AblationConfig(
        name="high_diversity",
        description="MMR lambda=0.3 (aggressive diversity)",
        mmr_lambda=0.3,
    ),
]


@dataclass
class EvalResult:
    """Result of an evaluation run."""

    config_name: str
    metrics: dict[str, dict[str, float]]
    num_sessions: int
    total_latency_ms: float
    per_session_latency_ms: float
    timestamp: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class Evaluator:
    """End-to-end offline evaluation pipeline.

    Runs recommendation against MIND test data and computes all metrics.
    Supports ablation studies by running multiple configurations.

    Usage:
        evaluator = Evaluator(output_dir="data/eval_results")
        split = splitter.split(behaviors)
        results = evaluator.run_full_evaluation(split, articles, embeddings)
        evaluator.save_report(results)

    Args:
        output_dir: Directory for evaluation reports.
    """

    def __init__(
        self,
        output_dir: str | Path = "data/eval_results",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_impressions(
        self,
        behaviors: list[BehaviorRecord],
        score_fn,
        config_name: str = "default",
    ) -> EvalResult:
        """Evaluate a scoring function against behavior data.

        For each behavior (impression session), the scoring function
        assigns scores to each impression, and we measure how well
        the scores predict actual clicks.

        Args:
            behaviors: Behavior records with impressions and labels.
            score_fn: Callable(article_ids, user_history) → scores.
            config_name: Name of this evaluation run.

        Returns:
            EvalResult with aggregated metrics.
        """
        start = time.perf_counter()
        aggregator = MetricsAggregator()

        for behavior in behaviors:
            if not behavior.impressions:
                continue

            # Extract ground truth
            article_ids = [imp.article_id for imp in behavior.impressions]
            labels = [1 if imp.clicked else 0 for imp in behavior.impressions]

            if sum(labels) == 0:
                continue  # Skip sessions with no clicks

            # Get scores from the scoring function
            try:
                scores = score_fn(article_ids, behavior.history)
            except Exception as e:
                logger.warning(f"Scoring failed for session: {e}")
                continue

            if len(scores) != len(labels):
                logger.warning(
                    f"Score length mismatch: {len(scores)} vs {len(labels)}"
                )
                continue

            aggregator.add_session(labels, scores)

        total_ms = (time.perf_counter() - start) * 1000
        metrics = aggregator.aggregate()

        result = EvalResult(
            config_name=config_name,
            metrics=metrics,
            num_sessions=aggregator.num_sessions,
            total_latency_ms=total_ms,
            per_session_latency_ms=(
                total_ms / aggregator.num_sessions
                if aggregator.num_sessions > 0
                else 0
            ),
        )

        logger.info(
            f"Evaluation '{config_name}': {aggregator.num_sessions} sessions, "
            f"nDCG@10={metrics.get('ndcg@10', {}).get('mean', 0):.4f}, "
            f"MRR={metrics.get('mrr', {}).get('mean', 0):.4f}"
        )

        return result

    def run_ablation_study(
        self,
        behaviors: list[BehaviorRecord],
        score_fn_factory,
        ablations: Optional[list[AblationConfig]] = None,
    ) -> dict[str, EvalResult]:
        """Run ablation study with multiple configurations.

        Args:
            behaviors: Test behavior data.
            score_fn_factory: Callable(AblationConfig) → score_fn.
                Creates a scoring function for each ablation config.
            ablations: Ablation configurations to test.

        Returns:
            config_name → EvalResult mapping.
        """
        ablations = ablations or DEFAULT_ABLATIONS
        results: dict[str, EvalResult] = {}

        logger.info(f"Starting ablation study with {len(ablations)} configs")

        for ablation in ablations:
            logger.info(f"Running ablation: {ablation.name}")

            try:
                score_fn = score_fn_factory(ablation)
                result = self.evaluate_impressions(
                    behaviors, score_fn, config_name=ablation.name
                )
                result.extra["description"] = ablation.description
                results[ablation.name] = result
            except Exception as e:
                logger.error(f"Ablation '{ablation.name}' failed: {e}")

        # Compute incremental contributions
        if "full_pipeline" in results:
            baseline = results["full_pipeline"]
            for name, result in results.items():
                if name == "full_pipeline":
                    continue
                contribution = self._compute_contribution(baseline, result)
                result.extra["contribution"] = contribution

        return results

    def _compute_contribution(
        self, baseline: EvalResult, ablated: EvalResult
    ) -> dict[str, float]:
        """Compute the contribution of a removed component.

        contribution = baseline_metric - ablated_metric
        Positive = component helps, Negative = component hurts.
        """
        contributions: dict[str, float] = {}

        for metric_name in baseline.metrics:
            baseline_mean = baseline.metrics[metric_name].get("mean", 0)
            ablated_mean = ablated.metrics.get(metric_name, {}).get("mean", 0)
            contributions[metric_name] = round(baseline_mean - ablated_mean, 4)

        return contributions

    def save_report(
        self,
        results: dict[str, EvalResult],
        filename: str = "eval_report.json",
    ) -> Path:
        """Save evaluation results to JSON.

        Args:
            results: config_name → EvalResult mapping.
            filename: Output filename.

        Returns:
            Path to the saved report.
        """
        report = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "num_configs": len(results),
            "results": {},
        }

        for name, result in results.items():
            report["results"][name] = {
                "metrics": result.metrics,
                "num_sessions": result.num_sessions,
                "total_latency_ms": round(result.total_latency_ms, 0),
                "per_session_latency_ms": round(result.per_session_latency_ms, 1),
                "extra": result.extra,
            }

        # Add ablation comparison table
        if "full_pipeline" in results and len(results) > 1:
            report["ablation_summary"] = self._build_ablation_summary(results)

        output_path = self.output_dir / filename
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        logger.info(f"Evaluation report saved to {output_path}")
        return output_path

    def _build_ablation_summary(
        self, results: dict[str, EvalResult]
    ) -> dict[str, Any]:
        """Build a human-readable ablation comparison."""
        baseline = results["full_pipeline"]
        key_metrics = ["ndcg@10", "mrr", "auc"]

        summary: dict[str, Any] = {"baseline": {}, "ablations": {}}

        for metric in key_metrics:
            summary["baseline"][metric] = baseline.metrics.get(metric, {}).get(
                "mean", 0
            )

        for name, result in results.items():
            if name == "full_pipeline":
                continue

            ablation_summary: dict[str, Any] = {
                "description": result.extra.get("description", ""),
            }

            for metric in key_metrics:
                baseline_val = baseline.metrics.get(metric, {}).get("mean", 0)
                ablated_val = result.metrics.get(metric, {}).get("mean", 0)
                delta = baseline_val - ablated_val

                ablation_summary[metric] = {
                    "value": round(ablated_val, 4),
                    "delta": round(delta, 4),
                    "pct_change": (
                        round(-delta / baseline_val * 100, 1)
                        if baseline_val > 0
                        else 0
                    ),
                }

            summary["ablations"][name] = ablation_summary

        return summary

    def print_summary(self, results: dict[str, EvalResult]) -> None:
        """Print a formatted summary table to logger."""
        header = f"{'Config':<25} {'nDCG@10':>8} {'MRR':>8} {'AUC':>8} {'Sessions':>10}"
        logger.info("=" * 65)
        logger.info(header)
        logger.info("-" * 65)

        for name, result in results.items():
            ndcg = result.metrics.get("ndcg@10", {}).get("mean", 0)
            mrr_val = result.metrics.get("mrr", {}).get("mean", 0)
            auc_val = result.metrics.get("auc", {}).get("mean", 0)
            line = f"{name:<25} {ndcg:>8.4f} {mrr_val:>8.4f} {auc_val:>8.4f} {result.num_sessions:>10}"
            logger.info(line)

        logger.info("=" * 65)
