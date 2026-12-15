"""Stage 1 Experiment Runner: Baseline training, shift injection, and degradation logging."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import evaluate_frozen_model
from models.mlp_model import MLPClassifierWrapper
from models.tree_models import build_tree_models, train_and_save_tree_model
from preprocessing.data_loader import DatasetSplit, load_tabfsbench_dataset, load_uci_dataset
from preprocessing.feature_encoder import SourceOnlyPreprocessor
from shift_generation.categorical_shift import inject_categorical_proportion_shift
from shift_generation.multi_feature_shift import (
    compute_all_shift_diagnostics,
    inject_feature_masking,
    inject_multi_feature_shift,
)
from shift_generation.numerical_shift import (
    inject_numerical_location_shift,
    inject_numerical_scale_shift,
)


def load_dataset_by_key(key: str, cfg: Dict[str, Any], seed: int) -> DatasetSplit:
    """Load either a UCI dataset or a TabFSBench dataset by key."""
    uci_cfg = cfg["datasets"]["uci"]
    if key in uci_cfg:
        entry = uci_cfg[key]
        return load_uci_dataset(
            name=entry["name"],
            uci_id=entry["uci_id"],
            raw_dir=cfg["paths"]["raw_dir"],
            seed=seed,
            train_ratio=entry["train_ratio"],
            val_ratio=entry["val_ratio"],
            test_ratio=entry["test_ratio"],
        )
    if key.startswith("tabfs_"):
        ds_name = key.replace("tabfs_", "", 1)
        return load_tabfsbench_dataset(
            name=ds_name,
            tabfsbench_dir=cfg["paths"]["tabfsbench_dir"],
            seed=seed,
        )
    raise ValueError(f"Unknown dataset key: {key}")


def _rank_features_by_rf(
    rf_model: Any,
    stats_all_cols: List[str],
    numerical_cols: List[str],
    categorical_cols: List[str],
) -> List[str]:
    """Return feature names sorted descending by RandomForest source importance."""
    ordered_cols = numerical_cols + categorical_cols
    importances = rf_model.feature_importances_
    paired = sorted(zip(ordered_cols, importances), key=lambda x: x[1], reverse=True)
    return [c for c, _ in paired]


def generate_shift_scenarios(
    split: DatasetSplit,
    preprocessor: SourceOnlyPreprocessor,
    ranked_cols: List[str],
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build deterministic shifted test splits across mild, moderate, and severe levels."""
    assert preprocessor.stats is not None
    stats = preprocessor.stats
    num_cols_ranked = [c for c in ranked_cols if c in stats.numerical_cols]
    cat_cols_ranked = [c for c in ranked_cols if c in stats.categorical_cols]

    top_num = num_cols_ranked[:2]
    low_num = num_cols_ranked[-2:] if len(num_cols_ranked) >= 4 else []
    top_cat = cat_cols_ranked[:2]
    top_any = ranked_cols[:2]

    scenarios: List[Dict[str, Any]] = [
        {
            "scenario": "clean",
            "severity": "none",
            "X_test": split.X_test,
        }
    ]

    for severity, params in cfg["shifts"]["severities"].items():
        if top_num:
            scenarios.append(
                {
                    "scenario": "num_location",
                    "severity": severity,
                    "X_test": inject_numerical_location_shift(
                        split.X_test, top_num, stats, delta=params["delta"]
                    ),
                }
            )
            scenarios.append(
                {
                    "scenario": "num_scale",
                    "severity": severity,
                    "X_test": inject_numerical_scale_shift(
                        split.X_test, top_num, stats, alpha=params["alpha"]
                    ),
                }
            )
        if top_cat:
            scenarios.append(
                {
                    "scenario": "cat_proportion",
                    "severity": severity,
                    "X_test": inject_categorical_proportion_shift(
                        split.X_test, top_cat, stats, lam=params["lambda"], seed=split.seed
                    ),
                }
            )
        scenarios.append(
            {
                "scenario": "feature_masking",
                "severity": severity,
                "X_test": inject_feature_masking(
                    split.X_test,
                    top_any,
                    stats,
                    mask_frac=params["mask_frac"],
                    mode="reference",
                    seed=split.seed,
                ),
            }
        )
        # Multi-feature shift: top important + low-importance noise columns
        multi_num = list(dict.fromkeys(top_num + low_num))
        scenarios.append(
            {
                "scenario": "multi_feature",
                "severity": severity,
                "X_test": inject_multi_feature_shift(
                    split.X_test,
                    num_cols=multi_num,
                    cat_cols=top_cat,
                    stats=stats,
                    delta=params["delta"],
                    alpha=params["alpha"],
                    lam=params["lambda"],
                    seed=split.seed,
                ),
            }
        )

    return scenarios


def run_stage1(dataset_keys: List[str], seeds: List[int], cfg: Dict[str, Any]) -> None:
    """Run full Stage 1 baseline training, shift evaluation, and CSV aggregation."""
    records: List[Dict[str, Any]] = []
    models_dir = Path(cfg["paths"]["models_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    tables_dir = Path(cfg["paths"]["tables_dir"])
    logs_dir = Path(cfg["paths"]["logs_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    ece_bins = int(cfg["evaluation"]["ece_bins"])

    for ds_key in dataset_keys:
        for seed in seeds:
            print(f"[Stage 1] Dataset={ds_key} | Seed={seed}")
            split = load_dataset_by_key(ds_key, cfg, seed=seed)

            prep = SourceOnlyPreprocessor().fit(split.X_train)
            prep.save(processed_dir, split.name, seed)
            assert prep.stats is not None

            X_tr_tree = prep.transform_for_trees(split.X_train)
            X_tr_mlp = prep.transform_for_mlp(split.X_train)
            X_val_mlp = prep.transform_for_mlp(split.X_val)

            # Train frozen tree models
            tree_models = build_tree_models(
                seed=seed, num_classes=split.num_classes, cfg=cfg["models"]
            )
            for m_name, model in tree_models.items():
                train_and_save_tree_model(
                    model, m_name, X_tr_tree, split.y_train, models_dir, split.name, seed
                )

            # Train frozen PyTorch MLP
            mlp = MLPClassifierWrapper(
                in_features=X_tr_mlp.shape[1],
                num_classes=split.num_classes,
                seed=seed,
                cfg=cfg["models"]["mlp"],
            )
            mlp.fit(X_tr_mlp, split.y_train, X_val_mlp, split.y_val)
            mlp.save(models_dir, split.name, seed)

            ranked_cols = _rank_features_by_rf(
                tree_models["RandomForest"],
                prep.stats.all_cols,
                prep.stats.numerical_cols,
                prep.stats.categorical_cols,
            )
            scenarios = generate_shift_scenarios(split, prep, ranked_cols, cfg)

            # Track clean Macro-F1 per model for Delta-F1 computation
            clean_f1: Dict[str, float] = {}

            for sc in scenarios:
                X_sc = sc["X_test"]
                d_num, d_cat = compute_all_shift_diagnostics(split.X_train, X_sc, prep.stats)
                mean_w1 = float(np.mean(list(d_num.values()))) if d_num else 0.0
                max_w1 = float(np.max(list(d_num.values()))) if d_num else 0.0
                mean_js = float(np.mean(list(d_cat.values()))) if d_cat else 0.0
                max_js = float(np.max(list(d_cat.values()))) if d_cat else 0.0

                X_sc_tree = prep.transform_for_trees(X_sc)
                X_sc_mlp = prep.transform_for_mlp(X_sc)

                all_models = {**tree_models, "MLP": mlp}
                for m_name, m_obj in all_models.items():
                    X_eval = X_sc_mlp if m_name == "MLP" else X_sc_tree
                    metrics = evaluate_frozen_model(
                        m_obj, X_eval, split.y_test, num_classes=split.num_classes, n_bins=ece_bins
                    )
                    if sc["scenario"] == "clean":
                        clean_f1[m_name] = metrics["macro_f1"]
                    delta_f1 = clean_f1[m_name] - metrics["macro_f1"]

                    records.append(
                        {
                            "dataset": split.name,
                            "task": split.task,
                            "seed": seed,
                            "model": m_name,
                            "scenario": sc["scenario"],
                            "severity": sc["severity"],
                            "mean_w1_norm": mean_w1,
                            "max_w1_norm": max_w1,
                            "mean_js": mean_js,
                            "max_js": max_js,
                            **metrics,
                            "delta_f1": delta_f1,
                        }
                    )

    df_raw = pd.DataFrame(records)
    raw_log_path = logs_dir / "stage1_per_seed.csv"
    df_raw.to_csv(raw_log_path, index=False)

    metric_cols = [
        "macro_f1",
        "balanced_acc",
        "auroc",
        "auprc",
        "brier",
        "ece",
        "delta_f1",
        "latency_ms_per_1k",
        "peak_mem_mb",
        "mean_w1_norm",
        "max_w1_norm",
        "mean_js",
        "max_js",
    ]
    grouped = df_raw.groupby(["dataset", "task", "model", "scenario", "severity"], as_index=False)
    agg_rows: List[Dict[str, Any]] = []
    for keys, grp in grouped:
        row: Dict[str, Any] = {
            "dataset": keys[0],
            "task": keys[1],
            "model": keys[2],
            "scenario": keys[3],
            "severity": keys[4],
            "n_seeds": len(grp),
        }
        for col in metric_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        agg_rows.append(row)

    df_agg = pd.DataFrame(agg_rows)
    agg_path = tables_dir / "stage1_baselines.csv"
    df_agg.to_csv(agg_path, index=False)
    print(f"[Stage 1] Saved per-seed logs to {raw_log_path}")
    print(f"[Stage 1] Saved aggregated baselines to {agg_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 RAFA Baselines")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/stage1_config.yaml",
        help="Path to stage1_config.yaml",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "tabfs_credit",
            "tabfs_heart",
            "tabfs_electricity",
            "tabfs_eyemovements",
            "adult_income",
            "bank_marketing",
        ],
        help="Dataset keys to evaluate",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional seed override (defaults to config seeds)",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seeds = args.seeds if args.seeds is not None else cfg["project"]["seeds"]
    run_stage1(args.datasets, seeds, cfg)


if __name__ == "__main__":
    main()
