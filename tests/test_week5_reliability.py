"""Unit tests for Week 5 RAFA distribution shift and permutation importance modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.mlp_model import MLPClassifierWrapper
from models.tree_models import build_tree_models
from preprocessing.feature_encoder import SourceOnlyPreprocessor
from reliability.distribution_shift import compute_distribution_shift
from reliability.feature_importance import compute_permutation_importance


def _make_synthetic_data(n: int = 300, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    num_a = rng.normal(0.0, 1.0, size=n)
    num_b = rng.normal(5.0, 2.0, size=n)
    cat_c = rng.choice(["alpha", "beta", "gamma"], size=n, p=[0.6, 0.3, 0.1])
    cat_d = rng.choice(["yes", "no"], size=n, p=[0.7, 0.3])

    logits = 2.0 * num_a + np.where(cat_c == "alpha", 1.0, -1.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0.0, 1.0, size=n) < probs).astype(np.int64)

    X = pd.DataFrame(
        {
            "num_a": num_a,
            "num_b": num_b,
            "cat_c": cat_c,
            "cat_d": cat_d,
        }
    )
    return X, y


def test_clean_distribution_near_zero() -> None:
    X_train, _ = _make_synthetic_data(n=400, seed=42)
    prep = SourceOnlyPreprocessor().fit(X_train)

    res = compute_distribution_shift(X_train, X_train.copy(), prep)
    assert res.ordered_cols == ["num_a", "num_b", "cat_c", "cat_d"]
    for col in res.ordered_cols:
        assert res.features[col].discrepancy == pytest.approx(0.0, abs=1e-9)


def test_location_shift_isolates_shifted_column() -> None:
    X_train, _ = _make_synthetic_data(n=400, seed=42)
    prep = SourceOnlyPreprocessor().fit(X_train)
    assert prep.stats is not None

    X_target = X_train.copy()
    delta = 3.0
    X_target["num_a"] = X_target["num_a"] + delta * prep.stats.num_stds["num_a"]

    res = compute_distribution_shift(X_train, X_target, prep)
    assert res.features["num_a"].discrepancy > 1.5
    assert res.features["num_b"].discrepancy == pytest.approx(0.0, abs=1e-9)
    assert res.features["cat_c"].discrepancy == pytest.approx(0.0, abs=1e-9)
    assert res.features["cat_d"].discrepancy == pytest.approx(0.0, abs=1e-9)


def test_unseen_categories_no_nan_or_inf() -> None:
    X_train, _ = _make_synthetic_data(n=300, seed=42)
    prep = SourceOnlyPreprocessor().fit(X_train)

    X_target = X_train.copy()
    X_target.iloc[:50, X_target.columns.get_loc("cat_c")] = "brand_new_category"

    res = compute_distribution_shift(X_train, X_target, prep)
    d_cat = res.features["cat_c"].discrepancy
    assert np.isfinite(d_cat)
    assert 0.0 < d_cat <= 1.0


def test_permutation_importance_tree_and_mlp() -> None:
    X_train, y_train = _make_synthetic_data(n=300, seed=42)
    X_val, y_val = _make_synthetic_data(n=150, seed=99)

    prep = SourceOnlyPreprocessor().fit(X_train)
    X_tr_tree = prep.transform_for_trees(X_train)
    X_tr_mlp = prep.transform_for_mlp(X_train)
    X_val_mlp = prep.transform_for_mlp(X_val)

    rf = build_tree_models(
        seed=42,
        num_classes=2,
        cfg={"random_forest": {"n_estimators": 30, "n_jobs": 1}},
    )["RandomForest"]
    rf.fit(X_tr_tree, y_train)

    imp_rf = compute_permutation_importance(
        model=rf,
        model_type="RandomForest",
        X_val=X_val,
        y_val=y_val,
        preprocessor=prep,
        n_repeats=5,
        seed=42,
    )
    weights_rf = [imp_rf.features[c].normalized_importance for c in imp_rf.ordered_cols]
    assert all(w >= 0.0 for w in weights_rf)
    assert sum(weights_rf) == pytest.approx(1.0, abs=1e-6)
    assert imp_rf.features["num_a"].normalized_importance > imp_rf.features["num_b"].normalized_importance

    mlp = MLPClassifierWrapper(
        in_features=X_tr_mlp.shape[1],
        num_classes=2,
        seed=42,
        cfg={"hidden_dims": [32, 16], "max_epochs": 15, "patience": 5, "batch_size": 64},
    )
    mlp.fit(X_tr_mlp, y_train, X_val_mlp, y_val)

    imp_mlp = compute_permutation_importance(
        model=mlp,
        model_type="MLP",
        X_val=X_val,
        y_val=y_val,
        preprocessor=prep,
        n_repeats=5,
        seed=42,
    )
    weights_mlp = [imp_mlp.features[c].normalized_importance for c in imp_mlp.ordered_cols]
    assert all(w >= 0.0 for w in weights_mlp)
    assert sum(weights_mlp) == pytest.approx(1.0, abs=1e-6)
