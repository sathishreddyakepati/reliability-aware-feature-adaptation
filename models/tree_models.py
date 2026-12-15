"""Tree-based base classifiers (Random Forest, XGBoost, LightGBM)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def build_tree_models(
    seed: int,
    num_classes: int,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Instantiate RandomForest, XGBoost, and LightGBM classifiers."""
    cfg = cfg or {}
    rf_cfg = cfg.get("random_forest", {})
    xgb_cfg = cfg.get("xgboost", {})
    lgb_cfg = cfg.get("lightgbm", {})

    xgb_objective = "binary:logistic" if num_classes == 2 else "multi:softprob"
    xgb_eval_metric = "logloss" if num_classes == 2 else "mlogloss"

    models: Dict[str, Any] = {
        "RandomForest": RandomForestClassifier(
            n_estimators=rf_cfg.get("n_estimators", 300),
            max_depth=rf_cfg.get("max_depth", None),
            random_state=seed,
            n_jobs=rf_cfg.get("n_jobs", -1),
        ),
        "XGBoost": XGBClassifier(
            n_estimators=xgb_cfg.get("n_estimators", 300),
            learning_rate=xgb_cfg.get("learning_rate", 0.05),
            max_depth=xgb_cfg.get("max_depth", 6),
            objective=xgb_objective,
            eval_metric=xgb_eval_metric,
            random_state=seed,
            n_jobs=xgb_cfg.get("n_jobs", -1),
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=lgb_cfg.get("n_estimators", 300),
            learning_rate=lgb_cfg.get("learning_rate", 0.05),
            num_leaves=lgb_cfg.get("num_leaves", 31),
            random_state=seed,
            verbose=lgb_cfg.get("verbose", -1),
            n_jobs=lgb_cfg.get("n_jobs", -1),
        ),
    }
    return models


def train_and_save_tree_model(
    model: Any,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    save_dir: str | Path,
    dataset_name: str,
    seed: int,
) -> Path:
    """Fit a tree model on X_train and save frozen checkpoint with joblib."""
    model.fit(X_train, y_train)
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{dataset_name}_{model_name}_seed{seed}.joblib"
    joblib.dump(model, ckpt_path)
    return ckpt_path
