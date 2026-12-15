"""Controlled categorical proportion shift generators and JS divergence diagnostics."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from preprocessing.feature_encoder import SourceReferenceStats


def inject_categorical_proportion_shift(
    X_test: pd.DataFrame,
    cols: Iterable[str],
    stats: SourceReferenceStats,
    lam: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Re-weight empirical category frequencies toward the minority category by factor lam.

    Target distribution: p_target = (1 - lam) * p_source + lam * e_minority,
    then resamples column j deterministically for each row in X_test.
    """
    rng = np.random.default_rng(seed)
    X_shifted = X_test.copy()
    n = len(X_shifted)

    for col in cols:
        if col not in stats.cat_probs:
            continue
        probs_dict = stats.cat_probs[col]
        cats = list(probs_dict.keys())
        if len(cats) <= 1:
            continue
        p_src = np.array([probs_dict[c] for c in cats], dtype=np.float64)
        p_src /= p_src.sum()

        minority_idx = int(np.argmin(p_src))
        e_min = np.zeros_like(p_src)
        e_min[minority_idx] = 1.0

        p_tgt = (1.0 - lam) * p_src + lam * e_min
        p_tgt /= p_tgt.sum()

        X_shifted[col] = rng.choice(cats, size=n, replace=True, p=p_tgt)

    return X_shifted


def compute_js_divergence(
    p_source_dict: Dict[str, float],
    target_series: pd.Series,
) -> float:
    """Compute Jensen-Shannon divergence D_j = JS(P_s(X_j), P_t(X_j)) in [0, 1]."""
    t_str = target_series.astype(str).replace({"nan": np.nan, "None": np.nan, "<NA>": np.nan}).dropna()
    if len(t_str) == 0:
        return 0.0
    t_counts = t_str.value_counts(normalize=True).to_dict()
    all_cats = sorted(set(p_source_dict.keys()) | set(t_counts.keys()))
    p = np.array([p_source_dict.get(c, 0.0) for c in all_cats], dtype=np.float64)
    q = np.array([t_counts.get(c, 0.0) for c in all_cats], dtype=np.float64)
    if p.sum() > 0:
        p /= p.sum()
    if q.sum() > 0:
        q /= q.sum()
    # scipy jensenshannon returns sqrt(JS); squaring with base=2 gives JS in [0, 1]
    js_dist = float(jensenshannon(p, q, base=2.0))
    return float(js_dist ** 2)


def diagnose_categorical_shifts(
    X_shifted: pd.DataFrame,
    stats: SourceReferenceStats,
) -> Dict[str, float]:
    """Return JS divergence D_j for all categorical columns."""
    return {
        col: compute_js_divergence(stats.cat_probs[col], X_shifted[col])
        for col in stats.categorical_cols
    }
