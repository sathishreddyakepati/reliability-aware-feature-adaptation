"""Selective feature adaptation via per-feature reliability gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from preprocessing.feature_encoder import SourceOnlyPreprocessor, SourceReferenceStats


@dataclass
class AdaptedBatchResult:
    """Adapted model input matrix and per-batch adaptation diagnostics."""

    X_adapted: np.ndarray
    gates: Dict[str, float]
    mean_gate: float
    adapted_fraction: float
    adapted_cols: List[str]


def adapt_features(
    X_target: pd.DataFrame,
    gates: Dict[str, float],
    preprocessor: SourceOnlyPreprocessor,
    model_type: str,
    stats: SourceReferenceStats | None = None,
    seed: int = 42,
    adapt_tol: float = 1e-6,
) -> AdaptedBatchResult:
    """Apply per-feature soft shrinkage to unlabeled X_target using reliability gates g_j.

    Numerical columns: x'_ij = mu_{s,j} + g_j * (x_ij - mu_{s,j}) after source imputation.
    Categorical columns:
      - Tree models: stochastic blend keeping observed category with prob g_j,
        else drawing from source cat_probs[col] (prob 1 - g_j).
      - MLP: deterministic blend of one-hot vectors toward source probability vector p_{s,j}:
        v'_ij = p_{s,j} + g_j * (v_ij - p_{s,j}).
    """
    ref_stats = stats if stats is not None else preprocessor.stats
    if ref_stats is None:
        raise ValueError("SourceReferenceStats must be provided or fitted on preprocessor.")

    num_arr, cat_arr = preprocessor._prepare_parts(X_target)
    is_mlp = model_type.lower() == "mlp"

    # 1. Numerical adaptation (in raw imputed space)
    num_out = None
    if num_arr is not None:
        num_adapted = num_arr.astype(np.float64, copy=True)
        for j, col in enumerate(ref_stats.numerical_cols):
            g_j = float(gates.get(col, 1.0))
            if g_j < 1.0 - adapt_tol:
                mu_s = float(ref_stats.num_means.get(col, 0.0))
                num_adapted[:, j] = mu_s + g_j * (num_adapted[:, j] - mu_s)
        if is_mlp:
            assert preprocessor._scaler is not None
            num_out = preprocessor._scaler.transform(num_adapted).astype(np.float32)
        else:
            num_out = num_adapted.astype(np.float32)

    # 2. Categorical adaptation
    cat_out = None
    if cat_arr is not None:
        if is_mlp:
            assert preprocessor._onehot_encoder is not None
            onehot_arr = preprocessor._onehot_encoder.transform(cat_arr).astype(np.float64)
            offset = 0
            for j, col in enumerate(ref_stats.categorical_cols):
                enc_cats = preprocessor._onehot_encoder.categories_[j]
                width = len(enc_cats)
                g_j = float(gates.get(col, 1.0))
                if g_j < 1.0 - adapt_tol:
                    src_probs = ref_stats.cat_probs.get(col, {})
                    p_vec = np.array(
                        [src_probs.get(str(c), 0.0) for c in enc_cats],
                        dtype=np.float64,
                    )
                    p_sum = float(p_vec.sum())
                    if p_sum > 0.0:
                        p_vec = p_vec / p_sum
                    block = onehot_arr[:, offset : offset + width]
                    onehot_arr[:, offset : offset + width] = p_vec + g_j * (block - p_vec)
                offset += width
            cat_out = onehot_arr.astype(np.float32)
        else:
            assert preprocessor._ordinal_encoder is not None
            cat_adapted = cat_arr.copy()
            rng = np.random.default_rng(seed)
            n_rows = cat_adapted.shape[0]
            for j, col in enumerate(ref_stats.categorical_cols):
                g_j = float(gates.get(col, 1.0))
                if g_j < 1.0 - adapt_tol:
                    src_probs = ref_stats.cat_probs.get(col, {})
                    if src_probs:
                        cats = list(src_probs.keys())
                        p_arr = np.array([src_probs[c] for c in cats], dtype=np.float64)
                        p_arr = p_arr / p_arr.sum()
                        replace_mask = rng.random(n_rows) >= g_j
                        n_rep = int(np.sum(replace_mask))
                        if n_rep > 0:
                            cat_adapted[replace_mask, j] = rng.choice(cats, size=n_rep, p=p_arr)
            cat_out = preprocessor._ordinal_encoder.transform(cat_adapted).astype(np.float32)

    parts = [p for p in (num_out, cat_out) if p is not None]
    X_adapted = np.hstack(parts) if len(parts) > 1 else parts[0]

    ordered_gates = [float(gates.get(c, 1.0)) for c in ref_stats.all_cols]
    adapted_cols = [c for c in ref_stats.all_cols if float(gates.get(c, 1.0)) < 1.0 - adapt_tol]
    mean_gate = float(np.mean(ordered_gates)) if ordered_gates else 1.0
    adapted_fraction = float(len(adapted_cols) / len(ref_stats.all_cols)) if ref_stats.all_cols else 0.0

    return AdaptedBatchResult(
        X_adapted=X_adapted,
        gates={c: float(gates.get(c, 1.0)) for c in ref_stats.all_cols},
        mean_gate=mean_gate,
        adapted_fraction=adapted_fraction,
        adapted_cols=adapted_cols,
    )
