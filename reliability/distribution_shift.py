"""Per-feature distributional discrepancy between source training data and unlabeled target batch."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from preprocessing.feature_encoder import SourceOnlyPreprocessor, SourceReferenceStats


@dataclass
class FeatureDiscrepancy:
    """Discrepancy summary for a single original feature."""

    feature: str
    feature_type: str  # "numerical" or "categorical"
    discrepancy: float  # IQR-normalized W1 for numerical, JS^2 in [0, 1] for categorical
    raw_value: float  # raw W1 for numerical, JS^2 for categorical


@dataclass
class DistributionShiftResult:
    """Ordered per-feature discrepancy results across all original columns."""

    features: Dict[str, FeatureDiscrepancy]
    ordered_cols: List[str]

    def to_dict(self) -> Dict[str, Dict[str, float | str]]:
        """Convert to a plain dictionary keyed by feature name in exact column order."""
        return {
            col: {
                "feature_type": self.features[col].feature_type,
                "discrepancy": self.features[col].discrepancy,
                "raw_value": self.features[col].raw_value,
            }
            for col in self.ordered_cols
        }


def load_source_stats(stats_json_path: str | Path) -> SourceReferenceStats:
    """Load SourceReferenceStats from a saved Stage 1 *_stats.json file."""
    with open(stats_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return SourceReferenceStats(
        numerical_cols=data["numerical_cols"],
        categorical_cols=data["categorical_cols"],
        all_cols=data["all_cols"],
        num_means=data.get("num_means", {}),
        num_stds=data.get("num_stds", {}),
        num_medians=data.get("num_medians", {}),
        num_iqrs=data.get("num_iqrs", {}),
        cat_probs=data.get("cat_probs", {}),
        cat_modes=data.get("cat_modes", {}),
    )


def compute_distribution_shift(
    X_train: pd.DataFrame,
    X_target: pd.DataFrame,
    preprocessor: SourceOnlyPreprocessor,
    stats: SourceReferenceStats | None = None,
    eps_num: float = 1e-8,
    eps_cat: float = 1e-12,
) -> DistributionShiftResult:
    """Compute per-feature discrepancy between X_train and unlabeled X_target.

    Numerical features use IQR-normalized 1D Wasserstein distance:
        d_j = W1(x_train_j, x_target_j) / (IQR_s(X_j) + eps_num)
    Categorical features use squared Jensen-Shannon divergence (base 2, in [0, 1])
    over the union of source categories and an "__unknown__" bucket for unseen target values.
    """
    ref_stats = stats if stats is not None else preprocessor.stats
    if ref_stats is None:
        raise ValueError("SourceReferenceStats must be provided or fitted on preprocessor.")

    num_tr, cat_tr = preprocessor._prepare_parts(X_train)
    num_tg, cat_tg = preprocessor._prepare_parts(X_target)

    num_idx_map = {col: idx for idx, col in enumerate(ref_stats.numerical_cols)}
    cat_idx_map = {col: idx for idx, col in enumerate(ref_stats.categorical_cols)}

    features: Dict[str, FeatureDiscrepancy] = {}

    for col in ref_stats.all_cols:
        if col in num_idx_map:
            idx = num_idx_map[col]
            assert num_tr is not None and num_tg is not None
            x_s = num_tr[:, idx].astype(np.float64)
            x_t = num_tg[:, idx].astype(np.float64)
            raw_w1 = float(wasserstein_distance(x_s, x_t))
            iqr_s = float(ref_stats.num_iqrs.get(col, 1.0))
            d_j = float(raw_w1 / (iqr_s + eps_num))
            features[col] = FeatureDiscrepancy(
                feature=col,
                feature_type="numerical",
                discrepancy=d_j,
                raw_value=raw_w1,
            )
        elif col in cat_idx_map:
            idx = cat_idx_map[col]
            assert cat_tg is not None
            source_probs = ref_stats.cat_probs.get(col, {})
            known_cats = set(source_probs.keys())

            target_vals = [
                v if v in known_cats else "__unknown__"
                for v in cat_tg[:, idx].astype(str)
            ]
            all_cats = sorted(known_cats | {"__unknown__"})

            t_series = pd.Series(target_vals)
            t_counts = t_series.value_counts(normalize=True).to_dict()

            p_s = np.array([source_probs.get(c, 0.0) for c in all_cats], dtype=np.float64) + eps_cat
            p_t = np.array([t_counts.get(c, 0.0) for c in all_cats], dtype=np.float64) + eps_cat
            p_s /= p_s.sum()
            p_t /= p_t.sum()

            js_dist = float(jensenshannon(p_s, p_t, base=2.0))
            js_div = float(np.clip(js_dist ** 2, 0.0, 1.0))
            features[col] = FeatureDiscrepancy(
                feature=col,
                feature_type="categorical",
                discrepancy=js_div,
                raw_value=js_div,
            )
        else:
            raise KeyError(f"Column '{col}' in all_cols not found in numerical_cols or categorical_cols.")

    return DistributionShiftResult(features=features, ordered_cols=list(ref_stats.all_cols))
