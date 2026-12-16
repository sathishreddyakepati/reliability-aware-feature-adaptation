"""Source validation perturbation sensitivity for frozen Stage 1 classifiers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from preprocessing.feature_encoder import SourceOnlyPreprocessor, SourceReferenceStats
from reliability.feature_importance import _transform_for_model

logger = logging.getLogger(__name__)


@dataclass
class SingleFeatureSensitivity:
    """Perturbation sensitivity summary for a single original feature."""

    feature: str
    feature_type: str  # "numerical" or "categorical"
    raw_sensitivity: float  # Mean validation log-loss increase S_j
    normalized_sensitivity: float  # Max-normalized S_tilde_j in [0, 1]


@dataclass
class PerturbationSensitivityResult:
    """Ordered perturbation sensitivity results across all original features."""

    features: Dict[str, SingleFeatureSensitivity]
    ordered_cols: List[str]
    baseline_log_loss: float

    def to_dict(self) -> Dict[str, Dict[str, float | str]]:
        """Convert per-feature sensitivities to a plain dictionary in column order."""
        return {
            col: {
                "feature_type": self.features[col].feature_type,
                "raw_sensitivity": self.features[col].raw_sensitivity,
                "normalized_sensitivity": self.features[col].normalized_sensitivity,
            }
            for col in self.ordered_cols
        }


def compute_perturbation_sensitivity(
    model: Any,
    model_type: str,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    preprocessor: SourceOnlyPreprocessor,
    stats: SourceReferenceStats | None = None,
    deltas: Tuple[float, ...] = (0.5, 1.5, 3.0),
    lambdas: Tuple[float, ...] = (0.2, 0.5, 0.8),
    seed: int = 42,
    eps: float = 1e-12,
) -> PerturbationSensitivityResult:
    """Compute source validation perturbation sensitivity S_tilde_j over raw X_val.

    Numerical columns are perturbed by +/- delta * std_s across deltas.
    Categorical columns are resampled toward source cat_probs across lambdas.
    Sensitivities are max-normalized to [0, 1] (zero fallback if all S_j <= 0).
    """
    ref_stats = stats if stats is not None else preprocessor.stats
    if ref_stats is None:
        raise ValueError("SourceReferenceStats must be provided or fitted on preprocessor.")

    ordered_cols = list(ref_stats.all_cols)
    num_set = set(ref_stats.numerical_cols)
    cat_set = set(ref_stats.categorical_cols)

    X_val_base = _transform_for_model(X_val, preprocessor, model_type)
    probs_base = model.predict_proba(X_val_base)
    labels = list(range(probs_base.shape[1]))
    base_loss = float(log_loss(y_val, probs_base, labels=labels))

    raw_s: Dict[str, float] = {}
    feat_types: Dict[str, str] = {}

    for col_idx, col in enumerate(ordered_cols):
        loss_increases: List[float] = []
        if col in num_set:
            feat_types[col] = "numerical"
            std_s = float(ref_stats.num_stds.get(col, 1.0))
            for delta in deltas:
                for sign in (1.0, -1.0):
                    X_pert = X_val.copy()
                    X_pert[col] = X_pert[col].astype(np.float64) + sign * delta * std_s
                    X_pert_t = _transform_for_model(X_pert, preprocessor, model_type)
                    probs_pert = model.predict_proba(X_pert_t)
                    pert_loss = float(log_loss(y_val, probs_pert, labels=labels))
                    loss_increases.append(max(pert_loss - base_loss, 0.0))
        elif col in cat_set:
            feat_types[col] = "categorical"
            cat_probs = ref_stats.cat_probs.get(col, {})
            if not cat_probs:
                raw_s[col] = 0.0
                continue
            cats = list(cat_probs.keys())
            probs_arr = np.array([cat_probs[c] for c in cats], dtype=np.float64)
            probs_arr = probs_arr / probs_arr.sum()

            for sev_idx, lam in enumerate(lambdas):
                rng = np.random.default_rng(seed + col_idx * 100 + sev_idx)
                X_pert = X_val.copy()
                mask = rng.random(len(X_pert)) < lam
                n_rep = int(np.sum(mask))
                if n_rep > 0:
                    sampled = rng.choice(cats, size=n_rep, p=probs_arr)
                    col_vals = X_pert[col].astype(object).to_numpy().copy()
                    col_vals[mask] = sampled
                    X_pert[col] = col_vals
                X_pert_t = _transform_for_model(X_pert, preprocessor, model_type)
                probs_pert = model.predict_proba(X_pert_t)
                pert_loss = float(log_loss(y_val, probs_pert, labels=labels))
                loss_increases.append(max(pert_loss - base_loss, 0.0))
        else:
            raise KeyError(f"Column '{col}' not found in numerical_cols or categorical_cols.")

        raw_s[col] = float(np.mean(loss_increases)) if loss_increases else 0.0

    max_pos = max((max(v, 0.0) for v in raw_s.values()), default=0.0)
    if max_pos <= 0.0:
        logger.warning("All perturbation sensitivities <= 0.0; returning zeros.")
        norm_s = {col: 0.0 for col in ordered_cols}
    else:
        denom = max_pos + eps
        norm_s = {col: float(max(raw_s[col], 0.0) / denom) for col in ordered_cols}

    features = {
        col: SingleFeatureSensitivity(
            feature=col,
            feature_type=feat_types[col],
            raw_sensitivity=raw_s[col],
            normalized_sensitivity=norm_s[col],
        )
        for col in ordered_cols
    }

    return PerturbationSensitivityResult(
        features=features,
        ordered_cols=ordered_cols,
        baseline_log_loss=base_loss,
    )
