"""Unit tests for Week 6 RAFA sensitivity, reliability scoring, and feature adaptation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.mlp_model import MLPClassifierWrapper
from models.tree_models import build_tree_models
from preprocessing.feature_encoder import SourceOnlyPreprocessor
from reliability.perturbation_sensitivity import compute_perturbation_sensitivity
from reliability.reliability_score import (
    VALID_GATE_SHAPES,
    VALID_RISK_MODES,
    calibrate_eta,
    compute_discrepancy_deadzones,
    compute_reliability_scores,
)
from reliability.selective_feature_adaptation import adapt_features


def _make_synthetic_data(n: int = 300, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    num_a = rng.normal(2.0, 1.5, size=n)
    num_b = rng.normal(-1.0, 0.5, size=n)
    cat_c = rng.choice(["alpha", "beta", "gamma"], size=n, p=[0.6, 0.3, 0.1])
    cat_d = rng.choice(["yes", "no"], size=n, p=[0.7, 0.3])

    logits = 2.0 * (num_a - 2.0) + np.where(cat_c == "alpha", 1.2, -1.0)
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


def test_perturbation_sensitivity_tree_and_mlp() -> None:
    X_train, y_train = _make_synthetic_data(n=300, seed=42)
    X_val, y_val = _make_synthetic_data(n=150, seed=99)

    prep = SourceOnlyPreprocessor().fit(X_train)
    assert prep.stats is not None

    rf = build_tree_models(
        seed=42,
        num_classes=2,
        cfg={"random_forest": {"n_estimators": 30, "n_jobs": 1}},
    )["RandomForest"]
    rf.fit(prep.transform_for_trees(X_train), y_train)

    sens_rf = compute_perturbation_sensitivity(
        model=rf,
        model_type="RandomForest",
        X_val=X_val,
        y_val=y_val,
        preprocessor=prep,
    )
    assert sens_rf.ordered_cols == prep.stats.all_cols
    for col in sens_rf.ordered_cols:
        s_val = sens_rf.features[col].normalized_sensitivity
        assert 0.0 <= s_val <= 1.0

    mlp = MLPClassifierWrapper(
        in_features=prep.transform_for_mlp(X_train).shape[1],
        num_classes=2,
        seed=42,
        cfg={"hidden_dims": [32, 16], "max_epochs": 15, "patience": 5, "batch_size": 64},
    )
    mlp.fit(prep.transform_for_mlp(X_train), y_train, prep.transform_for_mlp(X_val), y_val)

    sens_mlp = compute_perturbation_sensitivity(
        model=mlp,
        model_type="MLP",
        X_val=X_val,
        y_val=y_val,
        preprocessor=prep,
    )
    assert sens_mlp.ordered_cols == prep.stats.all_cols
    for col in sens_mlp.ordered_cols:
        s_val = sens_mlp.features[col].normalized_sensitivity
        assert 0.0 <= s_val <= 1.0


def test_clean_zero_risk_leaves_inputs_unchanged() -> None:
    X_train, _ = _make_synthetic_data(n=200, seed=42)
    prep = SourceOnlyPreprocessor().fit(X_train)
    assert prep.stats is not None
    cols = prep.stats.all_cols

    zero_d = {c: 0.0 for c in cols}
    imp = {c: 1.0 / len(cols) for c in cols}
    sens = {c: 0.5 for c in cols}

    rel = compute_reliability_scores(
        discrepancies=zero_d,
        importances=imp,
        sensitivities=sens,
        ordered_cols=cols,
        eta=5.0,
        g_min=0.05,
        risk_mode="full_multiplicative",
        gate_shape="exponential",
    )
    assert all(rel.risk_scores[c] == 0.0 for c in cols)
    assert all(rel.gates[c] == pytest.approx(1.0, abs=1e-12) for c in cols)

    res_tree = adapt_features(X_train, rel.gates, prep, model_type="RandomForest")
    assert res_tree.adapted_fraction == 0.0
    assert res_tree.mean_gate == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(res_tree.X_adapted, prep.transform_for_trees(X_train), atol=1e-6)

    res_mlp = adapt_features(X_train, rel.gates, prep, model_type="MLP")
    assert res_mlp.adapted_fraction == 0.0
    np.testing.assert_allclose(res_mlp.X_adapted, prep.transform_for_mlp(X_train), atol=1e-6)


def test_large_risk_shrinks_shifted_features_toward_source() -> None:
    X_train, _ = _make_synthetic_data(n=250, seed=42)
    prep = SourceOnlyPreprocessor().fit(X_train)
    assert prep.stats is not None
    cols = prep.stats.all_cols

    X_shifted = X_train.copy()
    X_shifted["num_a"] = X_shifted["num_a"] + 10.0 * prep.stats.num_stds["num_a"]
    X_shifted["cat_c"] = "gamma"

    disc = {"num_a": 10.0, "num_b": 0.0, "cat_c": 0.9, "cat_d": 0.0}
    imp = {"num_a": 0.5, "num_b": 0.1, "cat_c": 0.3, "cat_d": 0.1}
    sens = {"num_a": 1.0, "num_b": 0.1, "cat_c": 0.8, "cat_d": 0.1}

    rel = compute_reliability_scores(
        discrepancies=disc,
        importances=imp,
        sensitivities=sens,
        ordered_cols=cols,
        eta=10.0,
        g_min=0.05,
        risk_mode="full_multiplicative",
        gate_shape="exponential",
    )
    assert rel.gates["num_a"] == pytest.approx(0.05, abs=1e-4)
    assert rel.gates["cat_c"] < 0.2
    assert rel.gates["num_b"] == pytest.approx(1.0, abs=1e-12)

    # Tree space: num_a raw mean should shrink close to mu_{s, num_a}
    res_tree = adapt_features(X_shifted, rel.gates, prep, model_type="RandomForest", seed=42)
    mu_a = prep.stats.num_means["num_a"]
    raw_shifted_mean = float(np.mean(X_shifted["num_a"]))
    adapted_mean = float(np.mean(res_tree.X_adapted[:, 0]))
    assert abs(adapted_mean - mu_a) < 0.1 * abs(raw_shifted_mean - mu_a)

    # MLP space: cat_c one-hot block should shrink toward p_{s, cat_c}
    res_mlp = adapt_features(X_shifted, rel.gates, prep, model_type="MLP", seed=42)
    assert prep._onehot_encoder is not None
    enc_cats_c = prep._onehot_encoder.categories_[0]
    p_c = np.array([prep.stats.cat_probs["cat_c"][str(c)] for c in enc_cats_c])
    num_dim = len(prep.stats.numerical_cols)
    adapted_c_block = res_mlp.X_adapted[:, num_dim : num_dim + len(enc_cats_c)]
    unadapted_c_block = prep.transform_for_mlp(X_shifted)[:, num_dim : num_dim + len(enc_cats_c)]
    dist_after = float(np.mean(np.linalg.norm(adapted_c_block - p_c, axis=1)))
    dist_before = float(np.mean(np.linalg.norm(unadapted_c_block - p_c, axis=1)))
    assert dist_after < 0.25 * dist_before


def test_all_ablation_modes_gate_shapes_and_calibrate_eta() -> None:
    cols = ["num_a", "num_b", "cat_c", "cat_d"]
    disc = {"num_a": 2.5, "num_b": 0.01, "cat_c": 0.6, "cat_d": 0.0}
    imp = {"num_a": 0.5, "num_b": 0.1, "cat_c": 0.3, "cat_d": 0.1}
    sens = {"num_a": 1.0, "num_b": 0.2, "cat_c": 0.7, "cat_d": 0.1}

    for risk_mode in VALID_RISK_MODES:
        for gate_shape in VALID_GATE_SHAPES:
            res = compute_reliability_scores(
                discrepancies=disc,
                importances=imp,
                sensitivities=sens,
                ordered_cols=cols,
                eta=2.0,
                g_min=0.05,
                risk_mode=risk_mode,
                gate_shape=gate_shape,
            )
            r_vals = np.array([res.risk_scores[c] for c in cols])
            g_vals = np.array([res.gates[c] for c in cols])
            assert np.all(np.isfinite(r_vals))
            assert np.all(np.isfinite(g_vals))
            assert np.all((g_vals >= 0.05 - 1e-12) & (g_vals <= 1.0 + 1e-12))

    eta = calibrate_eta(
        shifted_risk_scores=[0.2, 0.5, 1.0],
        clean_risk_scores=[0.0, 0.001, 0.002],
        gate_shape="exponential",
        g_min=0.05,
        target_gate=0.5,
        clean_min_gate=0.95,
    )
    assert eta > 0.0
    assert np.isfinite(eta)


def test_discrepancy_deadzone_preserves_clean_noise_and_attenuates_shift() -> None:
    X_train, _ = _make_synthetic_data(n=200, seed=42)
    prep = SourceOnlyPreprocessor().fit(X_train)
    assert prep.stats is not None
    cols = prep.stats.all_cols
    ftypes = {
        c: ("numerical" if c in prep.stats.numerical_cols else "categorical")
        for c in cols
    }

    val_d = {"num_a": 0.015, "num_b": 0.005, "cat_c": 0.001, "cat_d": 0.0005}
    deadzones = compute_discrepancy_deadzones(
        val_discrepancies=val_d,
        ordered_cols=cols,
        feature_types=ftypes,
        safety_factor=1.5,
        min_tau_num=0.02,
        min_tau_cat=0.002,
    )
    assert deadzones["num_a"] == pytest.approx(0.0225)
    assert deadzones["num_b"] == pytest.approx(0.02)
    assert deadzones["cat_c"] == pytest.approx(0.002)
    assert deadzones["cat_d"] == pytest.approx(0.002)

    imp = {c: 0.25 for c in cols}
    sens = {c: 0.5 for c in cols}

    # Noise below tau_j -> R_j == 0.0, g_j == 1.0, FAR == 0.0
    noisy_clean_d = {"num_a": 0.020, "num_b": 0.015, "cat_c": 0.0015, "cat_d": 0.001}
    for rm in VALID_RISK_MODES:
        rel_clean = compute_reliability_scores(
            discrepancies=noisy_clean_d,
            importances=imp,
            sensitivities=sens,
            ordered_cols=cols,
            eta=10.0,
            g_min=0.05,
            risk_mode=rm,
            gate_shape="exponential",
            deadzones=deadzones,
        )
        if rm != "additive":
            assert all(rel_clean.risk_scores[c] == 0.0 for c in cols)
            assert all(rel_clean.gates[c] == pytest.approx(1.0, abs=1e-12) for c in cols)
            adapted_clean = adapt_features(X_train, rel_clean.gates, prep, model_type="MLP")
            assert adapted_clean.adapted_fraction == 0.0

    # Large shift d_j >> tau_j still attenuates cleanly
    shifted_d = {"num_a": 3.0, "num_b": 0.01, "cat_c": 0.001, "cat_d": 0.001}
    rel_shift = compute_reliability_scores(
        discrepancies=shifted_d,
        importances=imp,
        sensitivities=sens,
        ordered_cols=cols,
        eta=10.0,
        g_min=0.05,
        risk_mode="full_multiplicative",
        gate_shape="exponential",
        deadzones=deadzones,
    )
    assert rel_shift.risk_scores["num_a"] > 0.3
    assert rel_shift.gates["num_a"] < 0.15
    assert rel_shift.gates["num_b"] == pytest.approx(1.0, abs=1e-12)
