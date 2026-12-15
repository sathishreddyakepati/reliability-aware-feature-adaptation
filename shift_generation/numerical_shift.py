"""Controlled numerical covariate shift generators and 1D Wasserstein diagnostics."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from preprocessing.feature_encoder import SourceReferenceStats


def inject_numerical_location_shift(
    X_test: pd.DataFrame,
    cols: Iterable[str],
    stats: SourceReferenceStats,
    delta: float,
) -> pd.DataFrame:
    """Apply location shift X'_j = X_j + delta * std_{s,j} to selected columns."""
    X_shifted = X_test.copy()
    for col in cols:
        if col not in stats.num_stds:
            continue
        std_s = stats.num_stds[col]
        X_shifted[col] = X_shifted[col].astype(np.float64) + delta * std_s
    return X_shifted


def inject_numerical_scale_shift(
    X_test: pd.DataFrame,
    cols: Iterable[str],
    stats: SourceReferenceStats,
    alpha: float,
) -> pd.DataFrame:
    """Apply scale shift X'_j = mu_{s,j} + alpha * (X_j - mu_{s,j}) to selected columns."""
    X_shifted = X_test.copy()
    for col in cols:
        if col not in stats.num_means:
            continue
        mu_s = stats.num_means[col]
        X_shifted[col] = mu_s + alpha * (X_shifted[col].astype(np.float64) - mu_s)
    return X_shifted


def compute_normalized_wasserstein(
    x_source: pd.Series | np.ndarray,
    x_target: pd.Series | np.ndarray,
    iqr_s: float,
    eps: float = 1e-8,
) -> float:
    """Compute IQR-normalized 1D Wasserstein distance d_j = W1(P_s, P_t) / (IQR_s + eps)."""
    xs = np.asarray(x_source, dtype=np.float64)
    xt = np.asarray(x_target, dtype=np.float64)
    xs = xs[~np.isnan(xs)]
    xt = xt[~np.isnan(xt)]
    if len(xs) == 0 or len(xt) == 0:
        return 0.0
    w1 = float(wasserstein_distance(xs, xt))
    return float(w1 / (iqr_s + eps))


def diagnose_numerical_shifts(
    X_train: pd.DataFrame,
    X_shifted: pd.DataFrame,
    stats: SourceReferenceStats,
) -> Dict[str, float]:
    """Return IQR-normalized 1D Wasserstein distance d_j for all numerical columns."""
    return {
        col: compute_normalized_wasserstein(
            X_train[col], X_shifted[col], stats.num_iqrs[col]
        )
        for col in stats.numerical_cols
    }
