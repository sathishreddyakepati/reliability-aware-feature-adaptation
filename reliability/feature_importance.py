"""Source validation permutation importance for frozen Stage 1 classifiers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from preprocessing.feature_encoder import SourceOnlyPreprocessor

logger = logging.getLogger(__name__)


@dataclass
class SingleFeatureImportance:
    """Permutation importance summary for a single original feature."""

    feature: str
    raw_importance: float  # Mean validation log-loss increase I_j
    std_importance: float  # Std of log-loss increase across repeats
    normalized_importance: float  # Non-negative normalized I_tilde_j summing to 1.0


@dataclass
class FeatureImportanceResult:
    """Ordered permutation importance results across all original features."""

    features: Dict[str, SingleFeatureImportance]
    ordered_cols: List[str]
    baseline_log_loss: float
    n_repeats: int

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        """Convert per-feature importances to a plain dictionary in column order."""
        return {
            col: {
                "raw_importance": self.features[col].raw_importance,
                "std_importance": self.features[col].std_importance,
                "normalized_importance": self.features[col].normalized_importance,
            }
            for col in self.ordered_cols
        }


def _transform_for_model(
    X_df: pd.DataFrame,
    preprocessor: SourceOnlyPreprocessor,
    model_type: str,
) -> np.ndarray:
    """Transform raw DataFrame using the appropriate frozen Stage 1 representation."""
    if model_type.lower() == "mlp":
        return preprocessor.transform_for_mlp(X_df)
    return preprocessor.transform_for_trees(X_df)


def compute_permutation_importance(
    model: Any,
    model_type: str,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    preprocessor: SourceOnlyPreprocessor,
    n_repeats: int = 10,
    seed: int = 42,
    eps: float = 1e-12,
) -> FeatureImportanceResult:
    """Compute source validation permutation importance over raw X_val columns.

    Permutes each original column in X_val before applying transform_for_trees()
    or transform_for_mlp(), ensuring one-hot encoded MLP features stay aligned
    1-to-1 with the d original features.
    """
    if preprocessor.stats is None:
        raise ValueError("SourceOnlyPreprocessor must be fitted before computing importance.")

    ordered_cols = list(preprocessor.stats.all_cols)
    d = len(ordered_cols)
    if d == 0:
        raise ValueError("No features found in preprocessor.stats.all_cols.")

    X_val_base = _transform_for_model(X_val, preprocessor, model_type)
    probs_base = model.predict_proba(X_val_base)
    labels = list(range(probs_base.shape[1]))
    base_loss = float(log_loss(y_val, probs_base, labels=labels))

    raw_means: Dict[str, float] = {}
    raw_stds: Dict[str, float] = {}

    for col_idx, col in enumerate(ordered_cols):
        deltas = np.empty(n_repeats, dtype=np.float64)
        for rep in range(n_repeats):
            rng = np.random.default_rng(seed + rep * 1000 + col_idx)
            X_perm = X_val.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            X_perm_t = _transform_for_model(X_perm, preprocessor, model_type)
            probs_perm = model.predict_proba(X_perm_t)
            perm_loss = float(log_loss(y_val, probs_perm, labels=labels))
            deltas[rep] = perm_loss - base_loss

        raw_means[col] = float(np.mean(deltas))
        raw_stds[col] = float(np.std(deltas, ddof=1)) if n_repeats > 1 else 0.0

    clipped = {col: max(raw_means[col], 0.0) for col in ordered_cols}
    total_pos = sum(clipped.values())

    if total_pos <= 0.0:
        logger.warning(
            "All permutation importances <= 0.0; falling back to uniform 1/d weights."
        )
        norm_weights = {col: 1.0 / d for col in ordered_cols}
    else:
        denom = total_pos + eps
        norm_weights = {col: float(clipped[col] / denom) for col in ordered_cols}
        # Re-normalize by exact sum so floating-point sum is 1.0
        weight_sum = sum(norm_weights.values())
        norm_weights = {col: float(w / weight_sum) for col, w in norm_weights.items()}

    features = {
        col: SingleFeatureImportance(
            feature=col,
            raw_importance=raw_means[col],
            std_importance=raw_stds[col],
            normalized_importance=norm_weights[col],
        )
        for col in ordered_cols
    }

    return FeatureImportanceResult(
        features=features,
        ordered_cols=ordered_cols,
        baseline_log_loss=base_loss,
        n_repeats=n_repeats,
    )
