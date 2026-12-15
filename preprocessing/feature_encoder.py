"""Source-only preprocessing and reference statistics extraction (zero leakage)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


@dataclass
class SourceReferenceStats:
    """Per-feature source statistics computed strictly on X_train."""

    numerical_cols: List[str]
    categorical_cols: List[str]
    all_cols: List[str]
    num_means: Dict[str, float] = field(default_factory=dict)
    num_stds: Dict[str, float] = field(default_factory=dict)
    num_medians: Dict[str, float] = field(default_factory=dict)
    num_iqrs: Dict[str, float] = field(default_factory=dict)
    cat_probs: Dict[str, Dict[str, float]] = field(default_factory=dict)
    cat_modes: Dict[str, str] = field(default_factory=dict)


class SourceOnlyPreprocessor:
    """Fits imputers, encoders, and scalers exclusively on X_train.

    Provides aligned feature matrices for both tree ensembles (imputed + ordinal
    categoricals) and neural networks (imputed + scaled numericals + one-hot
    categoricals), while preserving source reference statistics for Stage 2 RAFA.
    """

    def __init__(self) -> None:
        self.stats: SourceReferenceStats | None = None
        self._num_imputer: SimpleImputer | None = None
        self._cat_imputer: SimpleImputer | None = None
        self._ordinal_encoder: OrdinalEncoder | None = None
        self._scaler: StandardScaler | None = None
        self._onehot_encoder: OneHotEncoder | None = None
        self._fitted: bool = False

    def fit(self, X_train: pd.DataFrame) -> "SourceOnlyPreprocessor":
        """Fit all transformers and compute reference statistics on X_train only."""
        all_cols = list(X_train.columns)
        numerical_cols = [
            c for c in all_cols if pd.api.types.is_numeric_dtype(X_train[c])
        ]
        categorical_cols = [c for c in all_cols if c not in numerical_cols]

        num_means: Dict[str, float] = {}
        num_stds: Dict[str, float] = {}
        num_medians: Dict[str, float] = {}
        num_iqrs: Dict[str, float] = {}
        cat_probs: Dict[str, Dict[str, float]] = {}
        cat_modes: Dict[str, str] = {}

        if numerical_cols:
            self._num_imputer = SimpleImputer(strategy="median")
            num_arr = self._num_imputer.fit_transform(X_train[numerical_cols])
            self._scaler = StandardScaler()
            self._scaler.fit(num_arr)

            for idx, col in enumerate(numerical_cols):
                col_vals = num_arr[:, idx].astype(np.float64)
                q75, q25 = np.percentile(col_vals, [75, 25])
                num_means[col] = float(np.mean(col_vals))
                std_val = float(np.std(col_vals))
                num_stds[col] = std_val if std_val > 1e-8 else 1.0
                num_medians[col] = float(np.median(col_vals))
                iqr_val = float(q75 - q25)
                num_iqrs[col] = iqr_val if iqr_val > 1e-8 else num_stds[col]

        if categorical_cols:
            self._cat_imputer = SimpleImputer(strategy="most_frequent")
            cat_str = X_train[categorical_cols].astype(str)
            # Replace stringified 'nan' back to np.nan before imputing
            cat_str = cat_str.replace({"nan": np.nan, "None": np.nan, "<NA>": np.nan})
            cat_arr = self._cat_imputer.fit_transform(cat_str)

            self._ordinal_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
            self._ordinal_encoder.fit(cat_arr)

            self._onehot_encoder = OneHotEncoder(
                handle_unknown="ignore", sparse_output=False
            )
            self._onehot_encoder.fit(cat_arr)

            for idx, col in enumerate(categorical_cols):
                vals, counts = np.unique(cat_arr[:, idx], return_counts=True)
                total = float(np.sum(counts))
                probs = {str(v): float(c / total) for v, c in zip(vals, counts)}
                cat_probs[col] = probs
                cat_modes[col] = str(vals[int(np.argmax(counts))])

        self.stats = SourceReferenceStats(
            numerical_cols=numerical_cols,
            categorical_cols=categorical_cols,
            all_cols=all_cols,
            num_means=num_means,
            num_stds=num_stds,
            num_medians=num_medians,
            num_iqrs=num_iqrs,
            cat_probs=cat_probs,
            cat_modes=cat_modes,
        )
        self._fitted = True
        return self

    def _prepare_parts(self, X: pd.DataFrame) -> Tuple[np.ndarray | None, np.ndarray | None]:
        """Impute numerical and categorical blocks without refitting."""
        if not self._fitted or self.stats is None:
            raise RuntimeError("SourceOnlyPreprocessor must be fitted before transform.")

        num_arr = None
        cat_arr = None
        if self.stats.numerical_cols and self._num_imputer is not None:
            num_arr = self._num_imputer.transform(X[self.stats.numerical_cols])
        if self.stats.categorical_cols and self._cat_imputer is not None:
            cat_str = X[self.stats.categorical_cols].astype(str)
            cat_str = cat_str.replace({"nan": np.nan, "None": np.nan, "<NA>": np.nan})
            cat_arr = self._cat_imputer.transform(cat_str)
        return num_arr, cat_arr

    def transform_for_trees(self, X: pd.DataFrame) -> np.ndarray:
        """Transform DataFrame into numeric array for tree ensembles (ordinal cats)."""
        num_arr, cat_arr = self._prepare_parts(X)
        parts = []
        if num_arr is not None:
            parts.append(num_arr.astype(np.float32))
        if cat_arr is not None and self._ordinal_encoder is not None:
            parts.append(self._ordinal_encoder.transform(cat_arr).astype(np.float32))
        return np.hstack(parts) if len(parts) > 1 else parts[0]

    def transform_for_mlp(self, X: pd.DataFrame) -> np.ndarray:
        """Transform DataFrame into standardized + one-hot array for PyTorch MLP."""
        num_arr, cat_arr = self._prepare_parts(X)
        parts = []
        if num_arr is not None and self._scaler is not None:
            parts.append(self._scaler.transform(num_arr).astype(np.float32))
        if cat_arr is not None and self._onehot_encoder is not None:
            parts.append(self._onehot_encoder.transform(cat_arr).astype(np.float32))
        return np.hstack(parts) if len(parts) > 1 else parts[0]

    def save(self, processed_dir: str | Path, dataset_name: str, seed: int) -> Path:
        """Persist fitted preprocessor and JSON metadata to data/processed/."""
        if not self._fitted or self.stats is None:
            raise RuntimeError("Cannot save an unfitted preprocessor.")
        out_dir = Path(processed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib_path = out_dir / f"{dataset_name}_seed{seed}_preprocessor.joblib"
        json_path = out_dir / f"{dataset_name}_seed{seed}_stats.json"

        joblib.dump(self, joblib_path)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "numerical_cols": self.stats.numerical_cols,
                    "categorical_cols": self.stats.categorical_cols,
                    "all_cols": self.stats.all_cols,
                    "num_means": self.stats.num_means,
                    "num_stds": self.stats.num_stds,
                    "num_medians": self.stats.num_medians,
                    "num_iqrs": self.stats.num_iqrs,
                    "cat_probs": self.stats.cat_probs,
                    "cat_modes": self.stats.cat_modes,
                },
                f,
                indent=2,
            )
        return joblib_path
