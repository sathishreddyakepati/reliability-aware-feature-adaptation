"""Week 6 Full Evaluation Runner: 6 datasets x 4 models x 5 seeds with incremental saving."""

from __future__ import annotations

import argparse
import sys
import time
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
from experiments.run_week6_pilot import METHOD_SPECS, _build_val_shift_discrepancies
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


DEFAULT_DATASETS = [
    "adult_income",
    "bank_marketing",
    "tabfs_credit",
    "tabfs_heart",
    "tabfs_electricity",
    "tabfs_eyemovements",
]


def _load_or_compute_week5_all_severities(
    df_imp_cache: pd.DataFrame | None,
    df_shift_cache: pd.DataFrame | None,
    split: Any,
    prep: Any,
    stats: Any,
    models: Dict[str, Any],
    scenarios: List[Dict[str, Any]],
    seed: int,
) -> Tuple[Dict[str, Dict[str, float]], Dict[Tuple[str, str], Dict[str, float]]]:
    """Load I_tilde_j and test d_j/D_j keyed by (scenario, severity), computing any missing."""
    importances: Dict[str, Dict[str, float]] = {}
    discrepancies: Dict[Tuple[str, str], Dict[str, float]] = {}

    if df_imp_cache is not None:
        sub_imp = df_imp_cache[
            (df_imp_cache["dataset"] == split.name) & (df_imp_cache["seed"] == seed)
        ]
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

    if df_shift_cache is not None:
        sub_s = df_shift_cache[
            (df_shift_cache["dataset"] == split.name) & (df_shift_cache["seed"] == seed)
        ]
        for sc in scenarios:
            key = (sc["scenario"], sc["severity"])
            sc_sub = sub_s[
                (sub_s["scenario"] == sc["scenario"]) & (sub_s["severity"] == sc["severity"])
            ]
            if len(sc_sub) == len(stats.all_cols):
                discrepancies[key] = dict(zip(sc_sub["feature"], sc_sub["discrepancy"]))

    for sc in scenarios:
        key = (sc["scenario"], sc["severity"])
        if key not in discrepancies:
            s_res = compute_distribution_shift(
                X_train=split.X_train,
                X_target=sc["X_test"],
                preprocessor=prep,
                stats=stats,
            )
            discrepancies[key] = {
                c: s_res.features[c].discrepancy for c in s_res.ordered_cols
            }

    return importances, discrepancies


def _merge_dataset_csv(csv_path: Path, dataset_name: str, new_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """Replace rows for dataset_name in csv_path (if it exists) and write atomically."""
    df_new = pd.DataFrame(new_rows)
    if csv_path.exists():
        df_old = pd.read_csv(csv_path)
        if "dataset" in df_old.columns:
            df_old = df_old[df_old["dataset"] != dataset_name]
            df_out = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df_out = df_new
    else:
        df_out = df_new
    df_out.to_csv(csv_path, index=False)
    return df_out


def _write_summary(df_seed: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Aggregate per-seed metrics into week6_summary.csv."""
    metric_cols = [
        "macro_f1",
        "balanced_acc",
        "auroc",
        "auprc",
        "brier",
        "ece",
        "delta_f1_vs_unadapted",
        "false_adaptation_rate",
        "mean_gate",
        "adapted_fraction",
        "latency_ms_per_1k",
        "peak_mem_mb",
    ]
    group_cols = [
        "dataset",
        "task",
        "model",
        "scenario",
        "severity",
        "method",
        "risk_mode",
        "gate_shape",
    ]
    grouped = df_seed.groupby(group_cols, as_index=False)
    summary_rows: List[Dict[str, Any]] = []
    for keys, grp in grouped:
        row: Dict[str, Any] = {col: val for col, val in zip(group_cols, keys)}
        row["n_seeds"] = len(grp)
        for col in metric_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_dir / "week6_summary.csv", index=False)
    return df_summary


def run_full_week6(
    dataset_keys: List[str],
    seeds: List[int],
    week5_dir: Path | None,
    out_dir: Path,
    config_path: Path,
    g_min: float = 0.05,
    overwrite: bool = False,
) -> None:
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    _save_run_metadata(out_dir, config_path)

    processed_dir = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    ece_bins = int(cfg["evaluation"]["ece_bins"])

    df_imp_cache = (
        pd.read_csv(week5_dir / "val_permutation_importance.csv")
        if week5_dir and (week5_dir / "val_permutation_importance.csv").exists()
        else None
    )
    df_shift_cache = (
        pd.read_csv(week5_dir / "test_distribution_shift.csv")
        if week5_dir and (week5_dir / "test_distribution_shift.csv").exists()
        else None
    )

    per_seed_csv = out_dir / "week6_per_seed.csv"

    for ds_key in dataset_keys:
        if not overwrite and per_seed_csv.exists():
            existing = pd.read_csv(per_seed_csv)
            done_seeds = set(existing[existing["dataset"] == ds_key]["seed"].unique().tolist())
            if set(seeds).issubset(done_seeds):
                print(f"[Week 6 Full] Skipping {ds_key} (all seeds {seeds} already in {per_seed_csv})", flush=True)
                continue

        ds_t0 = time.perf_counter()
        ds_sens_rows: List[Dict[str, Any]] = []
        ds_dz_rows: List[Dict[str, Any]] = []
        ds_eta_rows: List[Dict[str, Any]] = []
        ds_seed_rows: List[Dict[str, Any]] = []

        for seed in seeds:
            seed_t0 = time.perf_counter()
            print(f"[Week 6 Full] Starting Dataset={ds_key} | Seed={seed}", flush=True)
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
            scenarios = generate_shift_scenarios(split, prep, ranked_cols, cfg)

            importances, test_discrepancies = _load_or_compute_week5_all_severities(
                df_imp_cache, df_shift_cache, split, prep, stats, models, scenarios, seed
            )

            # 1. Validation perturbation sensitivity S_tilde_j
            sensitivities: Dict[str, Dict[str, float]] = {}
            for m_name, m_obj in models.items():
                m_t0 = time.perf_counter()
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
                    ds_sens_rows.append(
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
                print(
                    f"  [{ds_key} | seed={seed} | {m_name}] sensitivity done in {time.perf_counter() - m_t0:.1f}s",
                    flush=True,
                )

            # 2. Source-only deadzones & eta calibration on synthetic X_val shifts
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
                safety_factor=1.5,
                min_tau_num=0.02,
                min_tau_cat=0.002,
            )
            for col in stats.all_cols:
                ds_dz_rows.append(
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
            modes_and_shapes: List[Tuple[str, str]] = [
                (rm, "exponential") for rm in VALID_RISK_MODES
            ] + [
                ("full_multiplicative", "linear"),
                ("full_multiplicative", "sigmoid"),
            ]

            for m_name in models:
                imp_m = importances[m_name]
                sens_m = sensitivities[m_name]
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
                    ds_eta_rows.append(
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

            # 3. Evaluate unadapted vs RAFA & ablations across all scenarios/severities
            X_trees_cache = {
                (sc["scenario"], sc["severity"]): prep.transform_for_trees(sc["X_test"])
                for sc in scenarios
            }
            X_mlp_cache = {
                (sc["scenario"], sc["severity"]): prep.transform_for_mlp(sc["X_test"])
                for sc in scenarios
            }

            for m_name, m_obj in models.items():
                m_eval_t0 = time.perf_counter()
                for sc in scenarios:
                    sc_name = sc["scenario"]
                    sc_sev = sc["severity"]
                    X_sc = sc["X_test"]
                    d_sc = test_discrepancies[(sc_name, sc_sev)]

                    X_eval_base = (
                        X_mlp_cache[(sc_name, sc_sev)]
                        if m_name == "MLP"
                        else X_trees_cache[(sc_name, sc_sev)]
                    )
                    base_metrics = evaluate_frozen_model(
                        m_obj,
                        X_eval_base,
                        split.y_test,
                        num_classes=split.num_classes,
                        n_bins=ece_bins,
                    )
                    unadapted_f1 = base_metrics["macro_f1"]

                    ds_seed_rows.append(
                        {
                            "dataset": split.name,
                            "task": split.task,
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
                            "adapted_fraction": 0.0,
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
                        ds_seed_rows.append(
                            {
                                "dataset": split.name,
                                "task": split.task,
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
                                "adapted_fraction": adapted.adapted_fraction,
                            }
                        )
                print(
                    f"  [{ds_key} | seed={seed} | {m_name}] eval done in {time.perf_counter() - m_eval_t0:.1f}s",
                    flush=True,
                )

            print(
                f"[Week 6 Full] Finished Dataset={ds_key} | Seed={seed} in {time.perf_counter() - seed_t0:.1f}s",
                flush=True,
            )

        # Incremental save per dataset
        _merge_dataset_csv(out_dir / "val_perturbation_sensitivity.csv", ds_key, ds_sens_rows)
        _merge_dataset_csv(out_dir / "discrepancy_deadzones.csv", ds_key, ds_dz_rows)
        _merge_dataset_csv(out_dir / "calibrated_eta.csv", ds_key, ds_eta_rows)
        df_seed_all = _merge_dataset_csv(per_seed_csv, ds_key, ds_seed_rows)
        df_summary = _write_summary(df_seed_all, out_dir)
        print(
            f"[Week 6 Full] Saved dataset={ds_key} ({time.perf_counter() - ds_t0:.1f}s) | total rows={len(df_seed_all)}",
            flush=True,
        )

    if not per_seed_csv.exists():
        print("[Verification] No per-seed CSV produced.", flush=True)
        return

    df_seed = pd.read_csv(per_seed_csv)
    df_summary = pd.read_csv(out_dir / "week6_summary.csv")

    seed_nans = int(df_seed.isna().sum().sum())
    seed_infs = int(np.isinf(df_seed.select_dtypes(include=[np.number]).values).sum())
    sum_nans = int(df_summary.isna().sum().sum())
    sum_infs = int(np.isinf(df_summary.select_dtypes(include=[np.number]).values).sum())
    print(
        f"\n[Verification] Total elapsed={time.perf_counter() - t_start:.1f}s | "
        f"week6_per_seed.csv shape={df_seed.shape}, NaNs={seed_nans}, Infs={seed_infs}",
        flush=True,
    )
    print(
        f"[Verification] week6_summary.csv shape={df_summary.shape}, NaNs={sum_nans}, Infs={sum_infs}",
        flush=True,
    )

    methods_to_show = [
        "unadapted",
        "rafa_full",
        "A1_shift_only",
        "A2_shift_importance",
        "A3_shift_sensitivity",
        "A4_additive",
    ]
    print("\n=== CLEAN PRESERVATION (FAR & Delta F1, mean±std) ===", flush=True)
    clean_df = df_summary[
        (df_summary["scenario"] == "clean")
        & (df_summary["method"].isin(methods_to_show[1:]))
    ]
    for ds in sorted(clean_df["dataset"].unique()):
        print(f"\n--- {ds} (clean) ---", flush=True)
        for _, r in clean_df[clean_df["dataset"] == ds].iterrows():
            print(
                f"  {r['model']:12s} | {r['method']:20s} | FAR={r['false_adaptation_rate_mean']:.4f}±{r['false_adaptation_rate_std']:.4f} "
                f"| dF1={r['delta_f1_vs_unadapted_mean']:+.4f}±{r['delta_f1_vs_unadapted_std']:.4f}",
                flush=True,
            )

    print("\n=== SEVERE multi_feature (Macro-F1 & 15-bin ECE, mean±std) ===", flush=True)
    mf_df = df_summary[
        (df_summary["scenario"] == "multi_feature")
        & (df_summary["severity"] == "severe")
        & (df_summary["method"].isin(methods_to_show))
    ]
    for ds in sorted(mf_df["dataset"].unique()):
        print(f"\n--- {ds} (severe multi_feature) ---", flush=True)
        for _, r in mf_df[mf_df["dataset"] == ds].iterrows():
            print(
                f"  {r['model']:12s} | {r['method']:20s} | F1={r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f} "
                f"| ECE={r['ece_mean']:.4f}±{r['ece_std']:.4f} "
                f"| dF1={r['delta_f1_vs_unadapted_mean']:+.4f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 6 Full RAFA Evaluation Runner")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument(
        "--week5-dir",
        type=str,
        default="results/runs/2026-12-16_week5_full_5seeds/",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results/runs/2026-12-16_week6_full_6ds_5seeds/",
    )
    parser.add_argument("--config", type=str, default="configs/stage1_config.yaml")
    parser.add_argument("--g-min", type=float, default=0.05)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_full_week6(
        dataset_keys=args.datasets,
        seeds=args.seeds,
        week5_dir=Path(args.week5_dir) if args.week5_dir else None,
        out_dir=Path(args.out_dir),
        config_path=Path(args.config),
        g_min=args.g_min,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
