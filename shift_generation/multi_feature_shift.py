"""Multi-feature shift, feature masking, and unified shift diagnostics."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from preprocessing.feature_encoder import SourceReferenceStats
from shift_generation.categorical_shift import (
    diagnose_categorical_shifts,
    inject_categorical_proportion_shift,
)
from shift_generation.numerical_shift import (
    diagnose_numerical_shifts,
    inject_numerical_location_shift,
    inject_numerical_scale_shift,
)


def inject_feature_masking(
    X_test: pd.DataFrame,
    cols: Iterable[str],
    stats: SourceReferenceStats,
    mask_frac: float,
    mode: str = "reference",
    seed: int = 42,
) -> pd.DataFrame:
    """Mask a fraction of rows in selected columns with reference values or NaN.

    mode='reference' replaces with source median (numerical) or mode (categorical),
    matching TabFSBench's feature-shift protocol; mode='nan' injects NaN.
    """
    rng = np.random.default_rng(seed)
    X_shifted = X_test.copy()
    n = len(X_shifted)
    n_mask = int(np.round(mask_frac * n))
    if n_mask <= 0:
        return X_shifted

    for col in cols:
        idx = rng.choice(n, size=n_mask, replace=False)
        if mode == "nan":
            if col in stats.num_medians:
                X_shifted[col] = X_shifted[col].astype(np.float64)
            X_shifted.loc[X_shifted.index[idx], col] = np.nan
        elif col in stats.num_medians:
            X_shifted[col] = X_shifted[col].astype(np.float64)
            X_shifted.loc[X_shifted.index[idx], col] = stats.num_medians[col]
        elif col in stats.cat_modes:
            X_shifted.loc[X_shifted.index[idx], col] = stats.cat_modes[col]
    return X_shifted


def inject_multi_feature_shift(
    X_test: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    stats: SourceReferenceStats,
    delta: float = 0.0,
    alpha: float = 1.0,
    lam: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Apply simultaneous numerical (location + scale) and categorical shifts."""
    X_out = X_test.copy()
    if num_cols and delta != 0.0:
        X_out = inject_numerical_location_shift(X_out, num_cols, stats, delta=delta)
    if num_cols and alpha != 1.0:
        X_out = inject_numerical_scale_shift(X_out, num_cols, stats, alpha=alpha)
    if cat_cols and lam > 0.0:
        X_out = inject_categorical_proportion_shift(X_out, cat_cols, stats, lam=lam, seed=seed)
    return X_out


def compute_all_shift_diagnostics(
    X_train: pd.DataFrame,
    X_shifted: pd.DataFrame,
    stats: SourceReferenceStats,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Return (numerical d_j dict, categorical D_j dict) for a shifted test split."""
    d_num = diagnose_numerical_shifts(X_train, X_shifted, stats)
    d_cat = diagnose_categorical_shifts(X_shifted, stats)
    return d_num, d_cat
