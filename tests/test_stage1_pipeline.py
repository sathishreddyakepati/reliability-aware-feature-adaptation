"""Unit tests verifying source-only preprocessing, shift generators, and model metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.metrics import compute_ece, evaluate_frozen_model
from models.mlp_model import MLPClassifierWrapper
from models.tree_models import build_tree_models
from preprocessing.feature_encoder import SourceOnlyPreprocessor
from shift_generation.categorical_shift import (
    compute_js_divergence,
    inject_categorical_proportion_shift,
)
from shift_generation.numerical_shift import (
    compute_normalized_wasserstein,
    inject_numerical_location_shift,
    inject_numerical_scale_shift,
)


def _make_synthetic_df(n: int = 200, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "num_a": rng.normal(10.0, 2.0, size=n),
            "num_b": rng.normal(-5.0, 1.0, size=n),
            "cat_a": rng.choice(["A", "B", "C"], size=n, p=[0.7, 0.2, 0.1]),
        }
    )
    y = ((X["num_a"] > 10.0).astype(int) ^ (X["cat_a"] == "C").astype(int)).to_numpy()
    return X, y


def test_source_only_preprocessor_no_leakage():
    X_train, _ = _make_synthetic_df(120, seed=1)
    X_test, _ = _make_synthetic_df(80, seed=2)
    X_test["num_a"] = X_test["num_a"] + 50.0  # extreme test shift

    prep = SourceOnlyPreprocessor().fit(X_train)
    assert prep.stats is not None
    # Source mean must reflect X_train (~10), not X_test (~60)
    assert abs(prep.stats.num_means["num_a"] - 10.0) < 1.0

    X_tr_tree = prep.transform_for_trees(X_train)
    X_te_mlp = prep.transform_for_mlp(X_test)
    assert X_tr_tree.shape == (120, 3)
    assert X_te_mlp.shape[0] == 80


def test_shift_generators_and_diagnostics():
    X_train, _ = _make_synthetic_df(200, seed=10)
    X_test, _ = _make_synthetic_df(100, seed=11)
    prep = SourceOnlyPreprocessor().fit(X_train)
    assert prep.stats is not None

    X_loc = inject_numerical_location_shift(X_test, ["num_a"], prep.stats, delta=3.0)
    d_loc = compute_normalized_wasserstein(
        X_train["num_a"], X_loc["num_a"], prep.stats.num_iqrs["num_a"]
    )
    assert d_loc > 1.5

    X_scale = inject_numerical_scale_shift(X_test, ["num_b"], prep.stats, alpha=4.0)
    d_scale = compute_normalized_wasserstein(
        X_train["num_b"], X_scale["num_b"], prep.stats.num_iqrs["num_b"]
    )
    assert d_scale > 0.5

    X_cat = inject_categorical_proportion_shift(X_test, ["cat_a"], prep.stats, lam=0.8, seed=42)
    js = compute_js_divergence(prep.stats.cat_probs["cat_a"], X_cat["cat_a"])
    assert 0.1 < js <= 1.0


def test_models_and_metrics_end_to_end():
    X_train, y_train = _make_synthetic_df(160, seed=7)
    X_val, y_val = _make_synthetic_df(60, seed=8)
    X_test, y_test = _make_synthetic_df(60, seed=9)

    prep = SourceOnlyPreprocessor().fit(X_train)
    X_tr_t = prep.transform_for_trees(X_train)
    X_te_t = prep.transform_for_trees(X_test)
    X_tr_m = prep.transform_for_mlp(X_train)
    X_va_m = prep.transform_for_mlp(X_val)
    X_te_m = prep.transform_for_mlp(X_test)

    trees = build_tree_models(seed=42, num_classes=2)
    for name, model in trees.items():
        model.fit(X_tr_t, y_train)
        res = evaluate_frozen_model(model, X_te_t, y_test, num_classes=2)
        assert 0.0 <= res["macro_f1"] <= 1.0
        assert 0.0 <= res["ece"] <= 1.0

    mlp = MLPClassifierWrapper(
        in_features=X_tr_m.shape[1],
        num_classes=2,
        seed=42,
        cfg={"max_epochs": 5, "patience": 2},
    )
    mlp.fit(X_tr_m, y_train, X_va_m, y_val)
    res_mlp = evaluate_frozen_model(mlp, X_te_m, y_test, num_classes=2)
    assert 0.0 <= res_mlp["macro_f1"] <= 1.0
    assert compute_ece(y_test, mlp.predict_proba(X_te_m)) >= 0.0
