# Stage 1 Implementation Guide (Weeks 1–4)
**Project:** Reliability-Aware Feature Adaptation (RAFA) for Robust Tabular Classification under Feature Distribution Shift  
**Goal:** Build the reproducible codebase structure, ingest the standardized benchmark datasets (`TabFSBench`, `Adult Income`, `Bank Marketing`), implement controlled covariate shift generators across three severity levels, and establish verified 5-seed unadapted baselines (`Random Forest`, `XGBoost`, `LightGBM`, `MLP`).

---

## 1. Environment & Project Directory Setup

Create the modular directory structure specified in the 12-week proposal so that baseline models, shift generators, and the upcoming RAFA reliability modules remain cleanly decoupled:

```text
FeatureShiftResearch/
├── configs/
│   └── stage1_config.yaml
├── data/
│   ├── raw/
│   └── processed/
├── preprocessing/
│   ├── __init__.py
│   ├── data_loader.py
│   └── feature_encoder.py
├── shift_generation/
│   ├── __init__.py
│   ├── numerical_shift.py
│   ├── categorical_shift.py
│   └── multi_feature_shift.py
├── models/
│   ├── __init__.py
│   ├── tree_models.py
│   └── mlp_model.py
├── evaluation/
│   ├── __init__.py
│   └── metrics.py
├── experiments/
│   └── run_stage1_baselines.py
├── results/
│   ├── tables/
│   └── logs/
└── requirements.txt
```

### Recommended Python Environment (`requirements.txt`)
```text
numpy>=1.26.0
pandas>=2.1.0
scipy>=1.11.0
scikit-learn>=1.4.0
xgboost>=2.0.0
lightgbm>=4.2.0
torch>=2.2.0
ucimlrepo>=0.0.6
POT>=0.9.3
pyyaml>=6.0.1
```

---

## 2. Step-by-Step Stage 1 Execution Tasks

### Step 1: Data Ingestion & Leakage-Free Preprocessing (`preprocessing/`)
1. **Datasets to Load:**
   * **Primary Benchmark (`TabFSBench`):** Clone `https://github.com/LAMDASZ-ML/TabFSBench` into `data/raw/TabFSBench` and use its official train/validation/test split definitions and feature-shift scenarios.
   * **Independent UCI Benchmarks:** Load `Adult Income` (UCI ID `2`) and `Bank Marketing` (UCI ID `222`) via `ucimlrepo` or `scikit-learn`/`openml` using stratified `60% Train / 20% Validation / 20% Test` splits across 5 fixed seeds (`[42, 43, 44, 45, 46]`).
2. **Strict Source-Only Fitting Rule:**
   * Fit all imputers, scalers (`StandardScaler` for MLP; raw/ordinal for trees), and `OneHotEncoder(handle_unknown="ignore")` **exclusively on `X_train`**.
   * Save feature metadata (`numerical_cols`, `categorical_cols`, source means $\mu_{s,j}$, interquartile ranges $\text{IQR}_s(X_j)$, and source category probability vectors $p_{s,j}$) in `data/processed/` so Stage 2 (RAFA gating) uses identical reference statistics.

### Step 2: Controlled Feature-Shift Generation (`shift_generation/`)
Implement deterministic shift injectors applied **only to `X_test`** (never modifying `X_train` or `X_val`) across three severity levels (**Mild**, **Moderate**, **Severe**):

1. **Numerical Location Shift (`numerical_shift.py`):**
   $$X'_j = X_j + \delta \cdot \sigma_{s,j}, \quad \delta \in \{0.5\text{ (mild)}, \; 1.5\text{ (moderate)}, \; 3.0\text{ (severe)}\}$$
2. **Numerical Scale Shift (`numerical_shift.py`):**
   $$X'_j = \mu_{s,j} + \alpha (X_j - \mu_{s,j}), \quad \alpha \in \{1.5\text{ (mild)}, \; 2.5\text{ (moderate)}, \; 4.0\text{ (severe)}\}$$
3. **Categorical Proportion Shift (`categorical_shift.py`):**
   * Re-weight empirical category frequencies toward the minority category by mixing factor $\lambda \in \{0.2, 0.5, 0.8\}$ and resample column $j$.
4. **Feature Masking & Multi-Feature Shift (`multi_feature_shift.py`):**
   * Mask selected columns with `NaN` / median reference values, and construct simultaneous multi-column shifts (e.g., shifting top-2 important features alongside 2 low-importance noise features to verify RAFA's selectivity in Stage 2).

### Step 3: Base Classifier Training (`models/`)
Train four base classifiers per dataset and seed, saving frozen model checkpoints (`joblib` / `.pt`) to `results/models/`:
* **Random Forest (`RandomForestClassifier`):** `n_estimators=300`, `max_depth=None`, `n_jobs=-1`.
* **XGBoost (`XGBClassifier`):** `n_estimators=300`, `learning_rate=0.05`, `max_depth=6`, `eval_metric="logloss"`.
* **LightGBM (`LGBMClassifier`):** `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`.
* **MLP (`PyTorch`):** 2 hidden layers (`[256, 128]`), ReLU, Dropout `0.2`, BatchNorm, AdamW (`lr=1e-3`, `weight_decay=1e-4`), early stopping on `X_val` loss.

### Step 4: Baseline Evaluation & Degradation Logging (`evaluation/metrics.py`)
Evaluate every frozen baseline on both **Clean (`X_test`)** and **Shifted (`X'_test`)** splits across all 5 seeds, logging mean $\pm$ standard deviation to `results/tables/stage1_baselines.csv`:
* **Discrimination & Class Balance:** `Macro-F1`, `Balanced Accuracy`, `AUROC`, `AUPRC`.
* **Probability Calibration:** `Expected Calibration Error (ECE)` (15 uniform bins) and `Brier Score`.
* **Shift Degradation:**
  $$\Delta \text{F1} = \text{Macro-F1}(X_{\text{test}}) - \text{Macro-F1}(X'_{\text{test}})$$
* **Inference Efficiency:** Wall-clock inference time (ms per 1,000 samples) and peak memory footprint.

---

## 3. Starter Code Blueprint (`experiments/run_stage1_baselines.py`)

```python
import time
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, brier_score_loss
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error for binary classification probabilities."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if np.any(mask):
            bin_acc = np.mean(y_true[mask] == (y_prob[mask] >= 0.5))
            bin_conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / len(y_true)) * abs(bin_acc - bin_conf)
    return float(ece)


def inject_numerical_location_shift(
    X_test: pd.DataFrame, col: str, mu_s: float, std_s: float, delta: float
) -> pd.DataFrame:
    """Apply controlled location shift X'_j = X_j + delta * std_s."""
    X_shifted = X_test.copy()
    X_shifted[col] = X_shifted[col] + delta * std_s
    return X_shifted


def evaluate_frozen_model(model, X: pd.DataFrame, y: np.ndarray) -> dict:
    """Evaluate classification, calibration, and inference latency."""
    t0 = time.perf_counter()
    probs = model.predict_proba(X)[:, 1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 * (1000.0 / len(X))
    preds = (probs >= 0.5).astype(int)

    return {
        "macro_f1": f1_score(y, preds, average="macro"),
        "balanced_acc": balanced_accuracy_score(y, preds),
        "auroc": roc_auc_score(y, probs),
        "brier": brier_score_loss(y, probs),
        "ece": compute_ece(y, probs),
        "latency_ms_per_1k": elapsed_ms,
    }


def get_base_models(seed: int) -> dict:
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6, random_state=seed, eval_metric="logloss"
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1
        ),
    }
```

---

## 4. Stage 1 Completion Checklist (Gate to Stage 2)
- [ ] `TabFSBench`, `Adult Income`, and `Bank Marketing` downloaded and split across 5 fixed seeds (`42–46`).
- [ ] Source-only preprocessing verified (zero data leakage from validation or test sets).
- [ ] Numerical location/scale, categorical proportion, and multi-feature shift scripts verified with logged 1D Wasserstein ($d_j$) and JS divergence ($D_j$) diagnostics.
- [ ] Unadapted baseline table (`results/tables/stage1_baselines.csv`) generated showing clear $\Delta\text{F1}$ and `ECE` degradation under moderate and severe shifts.