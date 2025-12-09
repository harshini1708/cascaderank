"""
Lightweight Ranker — Stage 2 of the ranking pipeline.

Uses LightGBM LambdaRank to score ~1000 candidates down to ~100.
Fast inference (<20ms for 1000 candidates), interpretable feature
importance, and standard ML pipeline for training and evaluation.

Training:
  - Use MIND's click/no-click labels
  - Chronological train/val split
  - Optimize for nDCG@10
  - Save feature importance report
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from data.schema import Candidate, ScoredCandidate

logger = logging.getLogger(__name__)


class LightweightRanker:
    """LightGBM-based lightweight ranker.

    Stage 2 scoring: takes ~1000 candidates with pre-built features,
    scores them, and returns the top ~100.

    Supports both training (from labeled data) and inference
    (from pre-trained model).

    Args:
        model_path: Path to save/load the trained model.
        n_estimators: Number of boosting rounds.
        learning_rate: Learning rate.
        num_leaves: Maximum leaves per tree.
        output_k: Number of candidates to keep after ranking.
    """

    def __init__(
        self,
        model_path: str | Path = "data/models/ranker.lgbm",
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        output_k: int = 100,
    ):
        self.model_path = Path(model_path)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.output_k = output_k
        self._model = None
        self._feature_importance: Optional[dict[str, float]] = None
        self._feature_names: Optional[list[str]] = None

    def train(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        groups: np.ndarray,
        feature_names: Optional[list[str]] = None,
        val_features: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
        val_groups: Optional[np.ndarray] = None,
    ) -> dict:
        """Train the LightGBM ranker.

        Args:
            features: Feature matrix (n_samples, n_features).
            labels: Relevance labels (0/1 for click/no-click).
            groups: Group sizes for ranking (impressions per user session).
            feature_names: Names of features.
            val_features: Validation feature matrix.
            val_labels: Validation labels.
            val_groups: Validation group sizes.

        Returns:
            Training metrics dict.
        """
        import lightgbm as lgb

        logger.info(
            f"Training LightGBM ranker: {features.shape[0]} samples, "
            f"{features.shape[1]} features, {len(groups)} groups"
        )

        start = time.perf_counter()
        self._feature_names = feature_names

        train_set = lgb.Dataset(
            features,
            label=labels,
            group=groups,
            feature_name=feature_names,
        )

        valid_sets = [train_set]
        valid_names = ["train"]

        if val_features is not None and val_labels is not None and val_groups is not None:
            val_set = lgb.Dataset(
                val_features,
                label=val_labels,
                group=val_groups,
                feature_name=feature_names,
                reference=train_set,
            )
            valid_sets.append(val_set)
            valid_names.append("valid")

        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [5, 10],
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": 10,
            "verbose": -1,
            "seed": 42,
        }

        callbacks = [lgb.log_evaluation(period=50)]

        self._model = lgb.train(
            params,
            train_set,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

        train_time_ms = (time.perf_counter() - start) * 1000

        # Extract feature importance
        importance = self._model.feature_importance(importance_type="gain")
        if feature_names:
            self._feature_importance = {
                name: float(imp)
                for name, imp in zip(feature_names, importance)
            }
        else:
            self._feature_importance = {
                f"feature_{i}": float(imp)
                for i, imp in enumerate(importance)
            }

        # Sort by importance
        self._feature_importance = dict(
            sorted(
                self._feature_importance.items(),
                key=lambda x: x[1],
                reverse=True,
            )
        )

        logger.info(
            f"Ranker trained in {train_time_ms:.0f}ms. "
            f"Top features: {list(self._feature_importance.keys())[:5]}"
        )

        return {
            "train_time_ms": train_time_ms,
            "n_estimators": self._model.num_trees(),
            "feature_importance": self._feature_importance,
        }

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Score candidates using the trained model.

        Args:
            features: Feature matrix (n_candidates, n_features).

        Returns:
            Score array (n_candidates,).
        """
        if self._model is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")

        return self._model.predict(features)

    def rank(
        self,
        candidates: list[Candidate],
        features: np.ndarray,
        k: Optional[int] = None,
    ) -> list[ScoredCandidate]:
        """Score and rank candidates.

        Args:
            candidates: List of Stage 1 candidates.
            features: Feature matrix (same order as candidates).
            k: Number to keep (default: self.output_k).

        Returns:
            Top-k ScoredCandidates sorted by stage2_score.
        """
        k = k or self.output_k
        start = time.perf_counter()

        scores = self.predict(features)

        # Build scored candidates
        scored = []
        for i, (candidate, score) in enumerate(zip(candidates, scores)):
            feature_dict = None
            if self._feature_names:
                feature_dict = {
                    name: float(features[i, j])
                    for j, name in enumerate(self._feature_names)
                }

            scored.append(
                ScoredCandidate(
                    article_id=candidate.article_id,
                    source=candidate.source,
                    retrieval_score=candidate.retrieval_score,
                    stage2_score=float(score),
                    features=feature_dict,
                    article=candidate.article,
                )
            )

        # Sort by stage2_score descending
        scored.sort(key=lambda s: s.stage2_score or 0, reverse=True)

        latency_ms = (time.perf_counter() - start) * 1000
        logger.debug(
            f"Ranked {len(candidates)} → top {k} in {latency_ms:.1f}ms"
        )

        return scored[:k]

    def save(self, path: Optional[str | Path] = None) -> None:
        """Save model to disk."""
        if self._model is None:
            raise RuntimeError("No model to save")

        save_path = Path(path or self.model_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        self._model.save_model(str(save_path))

        # Save feature importance alongside
        if self._feature_importance:
            imp_path = save_path.with_suffix(".importance.json")
            with open(imp_path, "w") as f:
                json.dump(self._feature_importance, f, indent=2)

        logger.info(f"Ranker saved to {save_path}")

    def load(self, path: Optional[str | Path] = None) -> None:
        """Load model from disk."""
        import lightgbm as lgb

        load_path = Path(path or self.model_path)
        if not load_path.exists():
            raise FileNotFoundError(f"Model not found: {load_path}")

        self._model = lgb.Booster(model_file=str(load_path))

        # Load feature importance
        imp_path = load_path.with_suffix(".importance.json")
        if imp_path.exists():
            with open(imp_path) as f:
                self._feature_importance = json.load(f)
            self._feature_names = list(self._feature_importance.keys())

        logger.info(f"Ranker loaded from {load_path}")

    @property
    def feature_importance(self) -> Optional[dict[str, float]]:
        return self._feature_importance

    @property
    def is_trained(self) -> bool:
        return self._model is not None

    @property
    def stats(self) -> dict:
        return {
            "stage": "lightweight_ranker",
            "is_trained": self.is_trained,
            "output_k": self.output_k,
            "n_estimators": self.n_estimators,
            "top_features": (
                list(self._feature_importance.keys())[:5]
                if self._feature_importance
                else []
            ),
        }
