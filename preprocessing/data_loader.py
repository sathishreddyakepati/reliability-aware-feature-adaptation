"""Dataset loading and stratified 60/20/20 splitting for TabFSBench and UCI benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


@dataclass
class DatasetSplit:
    """Container for stratified train/val/test splits and task metadata."""

    name: str
    task: str  # "binary" or "multiclass"
    num_classes: int
    seed: int
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray


def _stratified_split(
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Split features and labels into stratified 60/20/20 train/val/test sets."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(1.0 - train_ratio), stratify=y, random_state=seed
    )
    rel_test = test_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=rel_test, stratify=y_temp, random_state=seed
    )
    return (
        X_train.reset_index(drop=True),
        y_train,
        X_val.reset_index(drop=True),
        y_val,
        X_test.reset_index(drop=True),
        y_test,
    )


def _encode_target(y_series: pd.Series) -> Tuple[np.ndarray, int]:
    """Encode target labels to contiguous integers [0, num_classes - 1]."""
    y_clean = y_series.astype(str).str.strip() if y_series.dtype == object else y_series
    le = LabelEncoder()
    y_enc = le.fit_transform(y_clean)
    return y_enc.astype(np.int64), len(le.classes_)


def load_tabfsbench_dataset(
    name: str,
    tabfsbench_dir: str | Path,
    seed: int,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
) -> DatasetSplit:
    """Load a classification dataset from the cloned TabFSBench repository."""
    ds_dir = Path(tabfsbench_dir) / "dataset" / name
    csv_path = ds_dir / f"{name}.csv"
    info_path = ds_dir / "info.json"

    if not csv_path.exists():
        raise FileNotFoundError(f"TabFSBench dataset CSV not found: {csv_path}")

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    task = info.get("task", "binary")
    if task not in ("binary", "multiclass"):
        raise ValueError(f"TabFSBench dataset '{name}' has unsupported task '{task}'")

    df = pd.read_csv(csv_path)
    # TabFSBench convention: last column is the target
    X = df.iloc[:, :-1].copy()
    y_raw = df.iloc[:, -1]
    y, num_classes = _encode_target(y_raw)

    X_train, y_train, X_val, y_val, X_test, y_test = _stratified_split(
        X, y, seed=seed, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio
    )
    return DatasetSplit(
        name=f"tabfs_{name}",
        task=task,
        num_classes=num_classes,
        seed=seed,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )


def load_uci_dataset(
    name: str,
    uci_id: int,
    raw_dir: str | Path,
    seed: int,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
) -> DatasetSplit:
    """Load a UCI dataset via ucimlrepo (with local CSV caching) and split 60/20/20."""
    cache_dir = Path(raw_dir) / "uci"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_csv = cache_dir / f"{name}_id{uci_id}.csv"

    if cache_csv.exists():
        df = pd.read_csv(cache_csv)
        X = df.iloc[:, :-1].copy()
        y_raw = df.iloc[:, -1]
    else:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=uci_id)
        X = dataset.data.features.copy()
        targets = dataset.data.targets
        y_raw = targets.iloc[:, 0] if isinstance(targets, pd.DataFrame) else targets
        # Normalize Adult Income trailing periods (e.g., '<=50K.' -> '<=50K')
        if name == "adult_income":
            y_raw = y_raw.astype(str).str.strip().str.rstrip(".")
        df_to_cache = X.copy()
        df_to_cache["__target__"] = y_raw.values
        df_to_cache.to_csv(cache_csv, index=False)

    # Replace '?' placeholders commonly found in UCI tabular files with NaN
    X = X.replace("?", np.nan)
    y, num_classes = _encode_target(y_raw)
    task = "binary" if num_classes == 2 else "multiclass"

    X_train, y_train, X_val, y_val, X_test, y_test = _stratified_split(
        X, y, seed=seed, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio
    )
    return DatasetSplit(
        name=name,
        task=task,
        num_classes=num_classes,
        seed=seed,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
