"""Week 5 Precompute Runner: Validation permutation importance & test distribution shift."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_stage1_baselines import (
    _rank_features_by_rf,
    generate_shift_scenarios,
    load_dataset_by_key,
)
from models.mlp_model import MLPClassifierWrapper
from reliability.distribution_shift import compute_distribution_shift, load_source_stats
from reliability.feature_importance import compute_permutation_importance


def _load_frozen_models(
    models_dir: Path, dataset_name: str, seed: int
) -> Dict[str, Any]:
    """Load frozen RandomForest, XGBoost, LightGBM, and MLP checkpoints."""
    models: Dict[str, Any] = {}
    for m_name in ("RandomForest", "XGBoost", "LightGBM"):
        ckpt_path = models_dir / f"{dataset_name}_{m_name}_seed{seed}.joblib"
        models[m_name] = joblib.load(ckpt_path)

    mlp_path = models_dir / f"{dataset_name}_MLP_seed{seed}.pt"
    ckpt = torch.load(mlp_path, map_location="cpu", weights_only=False)
    mlp = MLPClassifierWrapper(
        in_features=int(ckpt["in_features"]),
        num_classes=int(ckpt["num_classes"]),
        seed=int(ckpt["seed"]),
        cfg={
            "hidden_dims": ckpt["hidden_dims"],
            "dropout": ckpt["dropout"],
        },
    )
    mlp.model.load_state_dict({k: v.to(mlp.device) for k, v in ckpt["state_dict"].items()})
    mlp.model.eval()
    models["MLP"] = mlp
    return models


def _save_run_metadata(out_dir: Path, config_path: Path) -> None:
    """Save config snapshot, pip freeze, and git commit hash to out_dir."""
    shutil.copy2(config_path, out_dir / "stage1_config.yaml")

    pip_out = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    )
    (out_dir / "pip_freeze.txt").write_text(pip_out, encoding="utf-8")

    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        git_hash = "unknown"
    (out_dir / "git_commit.txt").write_text(git_hash + "\n", encoding="utf-8")


def run_precompute(
    dataset_keys: List[str],
    seeds: List[int],
    n_repeats: int,
    out_dir: Path,
    config_path: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    _save_run_metadata(out_dir, config_path)

    processed_dir = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])

    imp_rows: List[Dict[str, Any]] = []
    shift_rows: List[Dict[str, Any]] = []

    for ds_key in dataset_keys:
        for seed in seeds:
            split = load_dataset_by_key(ds_key, cfg, seed=seed)
            prep = joblib.load(processed_dir / f"{split.name}_seed{seed}_preprocessor.joblib")
            stats = load_source_stats(processed_dir / f"{split.name}_seed{seed}_stats.json")
            models = _load_frozen_models(models_dir, split.name, seed)

            # 1. Source validation permutation importance
            for m_name, m_obj in models.items():
                imp_res = compute_permutation_importance(
                    model=m_obj,
                    model_type=m_name,
                    X_val=split.X_val,
                    y_val=split.y_val,
                    preprocessor=prep,
                    n_repeats=n_repeats,
                    seed=seed,
                )
                weight_sum = sum(
                    imp_res.features[c].normalized_importance for c in imp_res.ordered_cols
                )
                assert np.isclose(weight_sum, 1.0, atol=1e-6), (
                    f"Importance sum != 1.0 for {split.name}/{m_name}: {weight_sum}"
                )
                for col in imp_res.ordered_cols:
                    f_imp = imp_res.features[col]
                    imp_rows.append(
                        {
                            "dataset": split.name,
                            "seed": seed,
                            "model": m_name,
                            "feature": col,
                            "raw_importance": f_imp.raw_importance,
                            "std_importance": f_imp.std_importance,
                            "normalized_importance": f_imp.normalized_importance,
                            "baseline_log_loss": imp_res.baseline_log_loss,
                            "n_repeats": imp_res.n_repeats,
                        }
                    )

            # 2. Test distribution shift (clean + severe scenarios)
            ranked_cols = _rank_features_by_rf(
                models["RandomForest"],
                stats.all_cols,
                stats.numerical_cols,
                stats.categorical_cols,
            )
            scenarios = generate_shift_scenarios(split, prep, ranked_cols, cfg)
            target_scenarios = [
                sc for sc in scenarios if sc["severity"] in ("none", "severe")
            ]

            for sc in target_scenarios:
                shift_res = compute_distribution_shift(
                    X_train=split.X_train,
                    X_target=sc["X_test"],
                    preprocessor=prep,
                    stats=stats,
                )
                for col in shift_res.ordered_cols:
                    f_disc = shift_res.features[col]
                    shift_rows.append(
                        {
                            "dataset": split.name,
                            "seed": seed,
                            "scenario": sc["scenario"],
                            "severity": sc["severity"],
                            "feature": col,
                            "feature_type": f_disc.feature_type,
                            "discrepancy": f_disc.discrepancy,
                            "raw_value": f_disc.raw_value,
                        }
                    )

    df_imp = pd.DataFrame(imp_rows)
    df_shift = pd.DataFrame(shift_rows)
    df_imp.to_csv(out_dir / "val_permutation_importance.csv", index=False)
    df_shift.to_csv(out_dir / "test_distribution_shift.csv", index=False)

    print(f"Saved {len(df_imp)} rows to {out_dir / 'val_permutation_importance.csv'}")
    print(f"Saved {len(df_shift)} rows to {out_dir / 'test_distribution_shift.csv'}")

    print("\n=== TOP-5 FEATURES BY NORMALIZED IMPORTANCE (I_tilde_j) ===")
    for (ds, s, m_name), grp in df_imp.groupby(["dataset", "seed", "model"]):
        top5 = grp.sort_values("normalized_importance", ascending=False).head(5)
        total_w = grp["normalized_importance"].sum()
        print(f"\n[{ds} | seed={s} | {m_name}] (sum={total_w:.6f})")
        for _, r in top5.iterrows():
            print(
                f"  {r['feature']:18s} | I_tilde={r['normalized_importance']:.4f} "
                f"| I_raw={r['raw_importance']:.5f}±{r['std_importance']:.5f}"
            )

    print("\n=== PER-FEATURE DISCREPANCY: CLEAN vs SEVERE num_location & cat_proportion ===")
    sub = df_shift[df_shift["scenario"].isin(["clean", "num_location", "cat_proportion"])]
    piv = sub.pivot_table(
        index=["feature", "feature_type"],
        columns="scenario",
        values="discrepancy",
    )[["clean", "num_location", "cat_proportion"]]
    print(piv.to_string(float_format=lambda x: f"{x:.6f}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 5 Precompute Runner")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/stage1_config.yaml")
    args = parser.parse_args()

    run_precompute(
        dataset_keys=args.datasets,
        seeds=args.seeds,
        n_repeats=args.n_repeats,
        out_dir=Path(args.out_dir),
        config_path=Path(args.config),
    )


if __name__ == "__main__":
    main()
