"""Week 6 Pilot Runner: Validation sensitivity, zero-leakage eta calibration, and RAFA evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import evaluate_frozen_model
from experiments.run_stage1_baselines import (
    _rank_features_by_rf,
    generate_shift_scenarios,
    load_dataset_by_key,
)
from experiments.run_week5_precompute import _load_frozen_models, _save_run_metadata
from reliability.distribution_shift import compute_distribution_shift, load_source_stats
from reliability.feature_importance import compute_permutation_importance
from reliability.perturbation_sensitivity import compute_perturbation_sensitivity
from reliability.reliability_score import (
    VALID_RISK_MODES,
    calibrate_eta,
    compute_discrepancy_deadzones,
    compute_reliability_scores,
    compute_risk_scores,
)
from reliability.selective_feature_adaptation import adapt_features
from shift_generation.categorical_shift import inject_categorical_proportion_shift
from shift_generation.multi_feature_shift import inject_multi_feature_shift
from shift_generation.numerical_shift import inject_numerical_location_shift


METHOD_SPECS: List[Tuple[str, str, str]] = [
    ("rafa_full", "full_multiplicative", "exponential"),
    ("A1_shift_only", "shift_only", "exponential"),
    ("A2_shift_importance", "shift_importance", "exponential"),
    ("A3_shift_sensitivity", "shift_sensitivity", "exponential"),
    ("A4_additive", "additive", "exponential"),
    ("A5_linear", "full_multiplicative", "linear"),
    ("A5_sigmoid", "full_multiplicative", "sigmoid"),
]


def _load_or_compute_week5(
    week5_dir: Path | None,
    split: Any,
    prep: Any,
    stats: Any,
    models: Dict[str, Any],
    scenarios: List[Dict[str, Any]],
    seed: int,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Load I_tilde_j and test d_j/D_j from week5_dir if available, else compute."""
    importances: Dict[str, Dict[str, float]] = {}
    discrepancies: Dict[str, Dict[str, float]] = {}

    imp_csv = week5_dir / "val_permutation_importance.csv" if week5_dir else None
    shift_csv = week5_dir / "test_distribution_shift.csv" if week5_dir else None

    if imp_csv and imp_csv.exists():
        df_imp = pd.read_csv(imp_csv)
        sub_imp = df_imp[(df_imp["dataset"] == split.name) & (df_imp["seed"] == seed)]
        for m_name in models:
            m_sub = sub_imp[sub_imp["model"] == m_name]
            if len(m_sub) == len(stats.all_cols):
                importances[m_name] = dict(
                    zip(m_sub["feature"], m_sub["normalized_importance"])
                )

    for m_name, m_obj in models.items():
        if m_name not in importances:
            imp_res = compute_permutation_importance(
                model=m_obj,
                model_type=m_name,
                X_val=split.X_val,
                y_val=split.y_val,
                preprocessor=prep,
                n_repeats=10,
                seed=seed,
            )
            importances[m_name] = {
                c: imp_res.features[c].normalized_importance for c in imp_res.ordered_cols
            }

    if shift_csv and shift_csv.exists():
        df_shift = pd.read_csv(shift_csv)
        sub_s = df_shift[(df_shift["dataset"] == split.name) & (df_shift["seed"] == seed)]
        for sc in scenarios:
            sc_sub = sub_s[sub_s["scenario"] == sc["scenario"]]
            if len(sc_sub) == len(stats.all_cols):
                discrepancies[sc["scenario"]] = dict(
                    zip(sc_sub["feature"], sc_sub["discrepancy"])
                )

    for sc in scenarios:
        sc_name = sc["scenario"]
        if sc_name not in discrepancies:
            s_res = compute_distribution_shift(
                X_train=split.X_train,
                X_target=sc["X_test"],
                preprocessor=prep,
                stats=stats,
            )
            discrepancies[sc_name] = {
                c: s_res.features[c].discrepancy for c in s_res.ordered_cols
            }

    return importances, discrepancies


def _build_val_shift_discrepancies(
    split: Any,
    prep: Any,
    stats: Any,
    ranked_cols: List[str],
    cfg: Dict[str, Any],
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Compute discrepancy on clean X_val and synthetic X_val shifts (zero test leakage)."""
    clean_res = compute_distribution_shift(split.X_train, split.X_val, prep, stats)
    clean_d = {c: clean_res.features[c].discrepancy for c in clean_res.ordered_cols}

    num_ranked = [c for c in ranked_cols if c in stats.numerical_cols]
    cat_ranked = [c for c in ranked_cols if c in stats.categorical_cols]
    top_num = num_ranked[:2]
    low_num = num_ranked[-2:] if len(num_ranked) >= 4 else []
    top_cat = cat_ranked[:2]

    sev_params = cfg["shifts"]["severities"]["severe"]
    val_shifted_batches: List[pd.DataFrame] = []
    if top_num:
        val_shifted_batches.append(
            inject_numerical_location_shift(
                split.X_val, top_num, stats, delta=sev_params["delta"]
            )
        )
    if top_cat:
        val_shifted_batches.append(
            inject_categorical_proportion_shift(
                split.X_val, top_cat, stats, lam=sev_params["lambda"], seed=split.seed
            )
        )
    multi_num = list(dict.fromkeys(top_num + low_num))
    val_shifted_batches.append(
        inject_multi_feature_shift(
            split.X_val,
            num_cols=multi_num,
            cat_cols=top_cat,
            stats=stats,
            delta=sev_params["delta"],
            alpha=sev_params["alpha"],
            lam=sev_params["lambda"],
            seed=split.seed,
        )
    )

    shifted_d_list: List[Dict[str, float]] = []
    for X_val_s in val_shifted_batches:
        res_s = compute_distribution_shift(split.X_train, X_val_s, prep, stats)
        shifted_d_list.append({c: res_s.features[c].discrepancy for c in res_s.ordered_cols})

    return clean_d, shifted_d_list


def run_pilot(
    dataset_keys: List[str],
    seeds: List[int],
    week5_dir: Path | None,
    out_dir: Path,
    config_path: Path,
    g_min: float = 0.05,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    _save_run_metadata(out_dir, config_path)

    processed_dir = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    ece_bins = int(cfg["evaluation"]["ece_bins"])

    sens_rows: List[Dict[str, Any]] = []
    deadzone_rows: List[Dict[str, Any]] = []
    eta_rows: List[Dict[str, Any]] = []
    pilot_rows: List[Dict[str, Any]] = []

    for ds_key in dataset_keys:
        for seed in seeds:
            split = load_dataset_by_key(ds_key, cfg, seed=seed)
            prep = joblib.load(processed_dir / f"{split.name}_seed{seed}_preprocessor.joblib")
            stats = load_source_stats(processed_dir / f"{split.name}_seed{seed}_stats.json")
            models = _load_frozen_models(models_dir, split.name, seed)

            ranked_cols = _rank_features_by_rf(
                models["RandomForest"],
                stats.all_cols,
                stats.numerical_cols,
                stats.categorical_cols,
            )
            all_scenarios = generate_shift_scenarios(split, prep, ranked_cols, cfg)
            target_scenarios = [
                sc for sc in all_scenarios if sc["severity"] in ("none", "severe")
            ]

            importances, test_discrepancies = _load_or_compute_week5(
                week5_dir, split, prep, stats, models, target_scenarios, seed
            )

            # 1. Validation perturbation sensitivity S_tilde_j
            sensitivities: Dict[str, Dict[str, float]] = {}
            for m_name, m_obj in models.items():
                sens_res = compute_perturbation_sensitivity(
                    model=m_obj,
                    model_type=m_name,
                    X_val=split.X_val,
                    y_val=split.y_val,
                    preprocessor=prep,
                    stats=stats,
                    seed=seed,
                )
                sensitivities[m_name] = {
                    c: sens_res.features[c].normalized_sensitivity
                    for c in sens_res.ordered_cols
                }
                for col in sens_res.ordered_cols:
                    f_s = sens_res.features[col]
                    sens_rows.append(
                        {
                            "dataset": split.name,
                            "seed": seed,
                            "model": m_name,
                            "feature": col,
                            "feature_type": f_s.feature_type,
                            "raw_sensitivity": f_s.raw_sensitivity,
                            "normalized_sensitivity": f_s.normalized_sensitivity,
                            "baseline_log_loss": sens_res.baseline_log_loss,
                        }
                    )

            # 2. Zero-leakage deadzone & eta calibration on synthetic X_val shifts
            clean_val_d, shifted_val_d_list = _build_val_shift_discrepancies(
                split, prep, stats, ranked_cols, cfg
            )
            feature_types = {
                c: ("numerical" if c in stats.numerical_cols else "categorical")
                for c in stats.all_cols
            }
            deadzones = compute_discrepancy_deadzones(
                val_discrepancies=clean_val_d,
                ordered_cols=stats.all_cols,
                feature_types=feature_types,
            )
            for col in stats.all_cols:
                deadzone_rows.append(
                    {
                        "dataset": split.name,
                        "seed": seed,
                        "feature": col,
                        "feature_type": feature_types[col],
                        "val_clean_discrepancy": clean_val_d[col],
                        "tau_j": deadzones[col],
                    }
                )

            calibrated_etas: Dict[Tuple[str, str, str], float] = {}

            for m_name in models:
                imp_m = importances[m_name]
                sens_m = sensitivities[m_name]

                modes_and_shapes: List[Tuple[str, str]] = [
                    (rm, "exponential") for rm in VALID_RISK_MODES
                ] + [
                    ("full_multiplicative", "linear"),
                    ("full_multiplicative", "sigmoid"),
                ]

                for rm, gs in modes_and_shapes:
                    clean_r = compute_risk_scores(
                        clean_val_d,
                        imp_m,
                        sens_m,
                        stats.all_cols,
                        risk_mode=rm,
                        deadzones=deadzones,
                    )
                    shifted_r_vals: List[float] = []
                    for d_shift in shifted_val_d_list:
                        r_s = compute_risk_scores(
                            d_shift,
                            imp_m,
                            sens_m,
                            stats.all_cols,
                            risk_mode=rm,
                            deadzones=deadzones,
                        )
                        shifted_r_vals.extend(r_s.values())

                    eta_val = calibrate_eta(
                        shifted_risk_scores=shifted_r_vals,
                        clean_risk_scores=list(clean_r.values()),
                        gate_shape=gs,
                        g_min=g_min,
                        target_gate=0.5,
                        clean_min_gate=0.95,
                        deadzones=deadzones,
                    )
                    calibrated_etas[(m_name, rm, gs)] = eta_val
                    eta_rows.append(
                        {
                            "dataset": split.name,
                            "seed": seed,
                            "model": m_name,
                            "risk_mode": rm,
                            "gate_shape": gs,
                            "calibrated_eta": eta_val,
                            "g_min": g_min,
                        }
                    )

            # 3. Evaluate unadapted vs RAFA & ablations on X_test
            multi_feature_risks: Dict[str, Dict[str, float]] = {}

            for sc in target_scenarios:
                sc_name = sc["scenario"]
                sc_sev = sc["severity"]
                X_sc = sc["X_test"]
                d_sc = test_discrepancies[sc_name]

                X_sc_tree = prep.transform_for_trees(X_sc)
                X_sc_mlp = prep.transform_for_mlp(X_sc)

                for m_name, m_obj in models.items():
                    X_eval_base = X_sc_mlp if m_name == "MLP" else X_sc_tree
                    base_metrics = evaluate_frozen_model(
                        m_obj,
                        X_eval_base,
                        split.y_test,
                        num_classes=split.num_classes,
                        n_bins=ece_bins,
                    )
                    unadapted_f1 = base_metrics["macro_f1"]

                    pilot_rows.append(
                        {
                            "dataset": split.name,
                            "seed": seed,
                            "model": m_name,
                            "scenario": sc_name,
                            "severity": sc_sev,
                            "method": "unadapted",
                            "risk_mode": "none",
                            "gate_shape": "none",
                            "eta": 0.0,
                            **base_metrics,
                            "delta_f1_vs_unadapted": 0.0,
                            "false_adaptation_rate": 0.0,
                            "mean_gate": 1.0,
                        }
                    )

                    for method_name, rm, gs in METHOD_SPECS:
                        eta_val = calibrated_etas[(m_name, rm, gs)]
                        rel = compute_reliability_scores(
                            discrepancies=d_sc,
                            importances=importances[m_name],
                            sensitivities=sensitivities[m_name],
                            ordered_cols=stats.all_cols,
                            eta=eta_val,
                            g_min=g_min,
                            risk_mode=rm,
                            gate_shape=gs,
                            deadzones=deadzones,
                        )
                        if method_name == "rafa_full" and sc_name == "multi_feature":
                            multi_feature_risks[m_name] = rel.risk_scores

                        adapted = adapt_features(
                            X_target=X_sc,
                            gates=rel.gates,
                            preprocessor=prep,
                            model_type=m_name,
                            stats=stats,
                            seed=seed,
                        )
                        ad_metrics = evaluate_frozen_model(
                            m_obj,
                            adapted.X_adapted,
                            split.y_test,
                            num_classes=split.num_classes,
                            n_bins=ece_bins,
                        )
                        far = adapted.adapted_fraction if sc_name == "clean" else 0.0
                        pilot_rows.append(
                            {
                                "dataset": split.name,
                                "seed": seed,
                                "model": m_name,
                                "scenario": sc_name,
                                "severity": sc_sev,
                                "method": method_name,
                                "risk_mode": rm,
                                "gate_shape": gs,
                                "eta": eta_val,
                                **ad_metrics,
                                "delta_f1_vs_unadapted": ad_metrics["macro_f1"] - unadapted_f1,
                                "false_adaptation_rate": far,
                                "mean_gate": adapted.mean_gate,
                            }
                        )

            # Print concise verification summary for this (dataset, seed)
            print(f"\n=== [{split.name} | seed={seed}] TOP-5 FEATURES BY S_tilde_j & FULL R_j (multi_feature) ===")
            for m_name in models:
                top_s = sorted(sensitivities[m_name].items(), key=lambda x: x[1], reverse=True)[:5]
                top_r = sorted(multi_feature_risks[m_name].items(), key=lambda x: x[1], reverse=True)[:5]
                s_str = ", ".join([f"{k} ({v:.3f})" for k, v in top_s])
                r_str = ", ".join([f"{k} ({v:.3f})" for k, v in top_r])
                print(f"  {m_name:12s} | S_tilde: {s_str}")
                print(f"  {'':12s} | R_full : {r_str}")

    df_sens = pd.DataFrame(sens_rows)
    df_dz = pd.DataFrame(deadzone_rows)
    df_eta = pd.DataFrame(eta_rows)
    df_pilot = pd.DataFrame(pilot_rows)

    df_sens.to_csv(out_dir / "val_perturbation_sensitivity.csv", index=False)
    df_dz.to_csv(out_dir / "discrepancy_deadzones.csv", index=False)
    df_eta.to_csv(out_dir / "calibrated_eta.csv", index=False)
    df_pilot.to_csv(out_dir / "pilot_results.csv", index=False)

    print("\n=== LEARNED DISCREPANCY DEADZONES (tau_j from clean X_val) ===")
    print(df_dz[["feature", "feature_type", "val_clean_discrepancy", "tau_j"]].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n=== CALIBRATED ETA (exponential gate) & CLEAN PRESERVATION ===")
    print(df_eta[df_eta["gate_shape"] == "exponential"].pivot(index="model", columns="risk_mode", values="calibrated_eta").to_string(float_format=lambda x: f"{x:.3f}"))

    clean_sub = df_pilot[(df_pilot["scenario"] == "clean") & (df_pilot["method"] != "unadapted")]
    print("\nClean X_test False Adaptation Rate & Delta F1:")
    print(
        clean_sub[["model", "method", "false_adaptation_rate", "delta_f1_vs_unadapted", "mean_gate"]]
        .to_string(index=False, float_format=lambda x: f"{x:.6f}")
    )

    print("\n=== COMPARISON: unadapted vs rafa_full vs A1-A5 (num_location, cat_proportion, multi_feature) ===")
    comp = df_pilot[df_pilot["scenario"].isin(["num_location", "cat_proportion", "multi_feature"])]
    for sc_name in ["num_location", "cat_proportion", "multi_feature"]:
        print(f"\n--- Scenario: {sc_name} (severe) ---")
        sub_c = comp[comp["scenario"] == sc_name][
            ["model", "method", "macro_f1", "ece", "brier", "delta_f1_vs_unadapted", "mean_gate"]
        ]
        print(sub_c.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 6 RAFA Pilot Runner")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--week5-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/stage1_config.yaml")
    parser.add_argument("--g-min", type=float, default=0.05)
    args = parser.parse_args()

    run_pilot(
        dataset_keys=args.datasets,
        seeds=args.seeds,
        week5_dir=Path(args.week5_dir) if args.week5_dir else None,
        out_dir=Path(args.out_dir),
        config_path=Path(args.config),
        g_min=args.g_min,
    )


if __name__ == "__main__":
    main()
