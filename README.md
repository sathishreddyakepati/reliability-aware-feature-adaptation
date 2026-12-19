# RAFA: Reliability-Aware Feature Adaptation

Research codebase for **Reliability-Aware Feature Adaptation (RAFA)** under tabular covariate and feature-marginal distribution shifts.

---

## 1. Project Overview & Mathematical Formulation

**RAFA** is an unsupervised, label-free, gradient-free, input-space adaptation framework for frozen tabular classifiers (`RandomForest`, `XGBoost`, `LightGBM`, and `MLP`). Under covariate/feature-marginal shift ($P_t(X) \neq P_s(X)$ with $P_t(Y \mid X) \approx P_s(Y \mid X)$), classifier weights remain strictly frozen while each feature $j \in \{1, \dots, d\}$ in an unlabeled target batch $X_t$ is selectively shrunk toward its source reference distribution only when it exhibits both distributional shift and predictive/sensitivity risk.

### Core Equations

1. **Per-Feature Distributional Discrepancy (Label-Free):**
   - **Numerical features** (IQR-normalized 1D Wasserstein distance, $\epsilon_{\text{num}} = 10^{-8}$):

     ```math
     d_j = \frac{W_1(x_{s,j}, x_{t,j})}{\mathrm{IQR}_s(X_j) + \epsilon_{\text{num}}}
     ```

   - **Categorical features** (base-2 squared Jensen-Shannon divergence in $[0, 1]$ with an `"__unknown__"` bucket for unseen target categories and $\epsilon_{\text{cat}} = 10^{-12}$ smoothing):

     ```math
     D_j = \mathrm{JSD}_2(p_{s,j} \parallel p_{t,j}) \in [0, 1]
     ```

2. **Source-Only Discrepancy Deadzone ($\tau_j$) & Effective Discrepancy:**
   To suppress finite-sample noise on clean target batches without touching test data, a per-feature noise floor $\tau_j$ is calibrated strictly on clean `X_val` vs. `X_train` ($\tau_{\min} = 0.02$ for numerical features, $0.002$ for categorical features):

   ```math
   \tau_j = \max(\tau_{\min},\; 1.5 \cdot d_{j,\mathrm{val}}), \qquad d_j^{\mathrm{eff}} = \max(0,\; d_j - \tau_j)
   ```

3. **Source-Validation Permutation Importance ($\tilde{I}_j$) & Perturbation Sensitivity ($\tilde{S}_j$):**
   Computed strictly on held-out labeled source validation data `(X_val, y_val)` by perturbing raw columns before model-specific encoding (keeping MLP one-hot blocks aligned 1-to-1 with the $d$ original features):
   - **Permutation Importance** ($n_{\text{repeats}} = 10$):

     ```math
     I_j = \mathbb{E}_r\left[\mathcal{L}\big(y_{\mathrm{val}}, P(X_{\mathrm{val}}^{\mathrm{perm},j})\big) - \mathcal{L}\big(y_{\mathrm{val}}, P(X_{\mathrm{val}})\big)\right], \qquad \tilde{I}_j = \frac{\max(I_j, 0)}{\sum_k \max(I_k, 0) + \epsilon}
     ```

   - **Perturbation Sensitivity** (symmetric $\pm \delta \sigma_{s,j}$ shifts for $\delta \in \{0.5, 1.5, 3.0\}$; categorical resampling toward $p_{s,j}$ for $\lambda \in \{0.2, 0.5, 0.8\}$):

     ```math
     \tilde{S}_j = \frac{\max(S_j, 0)}{\max_k \max(S_k, 0) + \epsilon} \in [0, 1]
     ```

4. **Reliability Risk Score ($R_j$) & Gating ($g_j$):**
   - **Full Multiplicative Risk Score** (ablation modes: `shift_only` (`A1`), `shift_importance` (`A2`), `shift_sensitivity` (`A3`), and `additive` (`A4`)):

     ```math
     R_j = d_j^{\mathrm{eff}} \cdot \tilde{I}_j \cdot \tilde{S}_j
     ```

   - **Exponential Reliability Gate** (bounded in $[g_{\min}, 1.0]$, default $g_{\min} = 0.05$; `linear` and `sigmoid` shapes supported for `A5`), where $\eta > 0$ is calibrated strictly on synthetic source validation shifts so median shifted gates target $0.5$ while clean validation gates remain $> 0.95$:

     ```math
     g_j = g_{\min} + (1 - g_{\min}) \exp(-\eta R_j)
     ```

5. **Selective Input-Space Feature Shrinkage:**
   - **Numerical** (after source median imputation, before `StandardScaler` for MLP):

     ```math
     x'_{ij} = \mu_{s,j} + g_j (x_{ij} - \mu_{s,j})
     ```

   - **Categorical:**
     - *Tree models:* keeps observed category with probability $g_j$, otherwise samples from $p_{s,j}$.
     - *MLP:* blends one-hot indicator vectors directly toward the source probability vector:

       ```math
       v'_{ij} = p_{s,j} + g_j (v_{ij} - p_{s,j})
       ```

---

## 2. Repository Layout & Anti-Leakage Rules

```text
FeatureShiftResearch/
├── configs/                  # Stage 1 & experiment YAML configurations (stage1_config.yaml)
├── data/processed/           # Fitted source-only preprocessors (.joblib) & reference stats (.json)
├── docs/                     # Implementation plans, profiling reports, and weekly summaries
├── evaluation/               # Classification, 15-bin ECE, Brier, latency, and tracemalloc memory metrics
├── experiments/              # Runners: Stage 1 baselines, Week 5 precompute, Week 6 pilot & full
├── models/                   # Frozen base classifiers (RandomForest, XGBoost, LightGBM, PyTorch MLP)
├── preprocessing/            # Stratified 60/20/20 data loaders & source-only feature encoders
├── reliability/              # Stage 2 RAFA: discrepancy, importance, sensitivity, deadzones, gating, adaptation
├── results/
│   ├── logs/                 # Per-seed Stage 1 logs (stage1_per_seed.csv)
│   ├── runs/                 # Dated, non-overwriting experiment run directories & metadata snapshots
│   └── tables/               # Aggregated Stage 1 baseline tables (stage1_baselines.csv)
├── shift_generation/         # Deterministic numerical, categorical, masking, and multi-feature shifts
└── tests/                    # Pytest unit & pipeline suites
```

### Anti-Leakage Contract
- **`X_train` / `y_train`:** Used exclusively to fit `SourceOnlyPreprocessor` (imputers, scalers, encoders, `SourceReferenceStats`) and train the frozen Stage 1 classifiers.
- **`X_val` / `y_val`:** Used exclusively for early stopping (`MLP`), computing $\tilde{I}_j$, $\tilde{S}_j$, source-only deadzones $\tau_j$ (`X_val` vs. `X_train`), and calibrating $\eta$ on synthetic `X_val` shifts. **Never** uses `X_test` or `y_test`.
- **`X_test` / `y_test`:** `X_test` is passed unlabeled to `compute_distribution_shift(...)` and `adapt_features(...)`; `y_test` is touched **only** inside `evaluate_frozen_model(...)` for final metric scoring.

---

## 3. Reproducibility & Current Progress (As of December 19, 2026)

- **5-Seed Protocol:** All experiments use fixed seeds `[42, 43, 44, 45, 46]` across 6 datasets: `adult_income`, `bank_marketing`, `tabfs_credit`, `tabfs_heart`, `tabfs_electricity`, and `tabfs_eyemovements` (3-class multiclass).
- **Non-Overwriting Run Artifacts:** Every run writes to a dated folder under `results/runs/` alongside `stage1_config.yaml`, `pip_freeze.txt`, and `git_commit.txt`.

### Commands

```powershell
# Run Stage 1 and Week 5–6 unit tests
.venv\Scripts\python.exe -m pytest tests/test_stage1_pipeline.py tests/test_week5_reliability.py tests/test_week6_rafa_engine.py -v

# Run Week 6 incremental evaluation per dataset (safe & resumable)
.venv\Scripts\python.exe experiments/run_week6_full.py `
  --datasets tabfs_heart --seeds 42 43 44 45 46 `
  --week5-dir results/runs/2026-12-16_week5_full_5seeds/ `
  --out-dir results/runs/2026-12-16_week6_full_6ds_5seeds/
```

### Current Status
- **Stage 1 (Weeks 1–4):** Completed across all 6 datasets × 4 models × 5 seeds (`results/tables/stage1_baselines.csv`, `results/logs/stage1_per_seed.csv`).
- **Week 5 (Precomputation):** Completed full 5-seed precomputation across all 6 datasets (`results/runs/2026-12-16_week5_full_5seeds/`).
- **Week 6 (RAFA Engine & Full 5-Seed Evaluation):** Implemented `perturbation_sensitivity.py`, `reliability_score.py` (with source-only `tau_j` deadzones), `selective_feature_adaptation.py`, and `tests/test_week6_rafa_engine.py` (5/5 passing). Completed the full 6-dataset × 4-model × 5-seed (`42–46`) evaluation in `results/runs/2026-12-16_week6_full_6ds_5seeds/` (`14,400` per-seed rows, `2,880` summary rows, `0` NaNs/Infs) plus `week7_handoff_summary.csv`/`.json`:
  - Clean preservation (`rafa_full`): `mean_gate` `0.9965–1.0000`, clean $\Delta F_1$ `-0.0012` overall (`FAR` `0.0125–0.1037` on large datasets, `0.1200–0.3273` on small-sample `tabfs_credit`/`tabfs_heart`).
  - Severe `multi_feature` $\Delta F_1$ vs. unadapted (`rafa_full`): `+0.1117` across `TreeEnsemble` (vs. `+0.0188` for `A1_shift_only`) and `+0.0972` across `MLP` (strong gains on 5/6 datasets; `-0.1183` drop isolated to small-sample `tabfs_heart`).
- **Next (Weeks 7–9):** Full ablation analysis (`A1`–`A8`), statistical significance testing, and final Stage 2/3 synthesis.

---

## 4. Known Design Choices & Limitations

- **Low-Cardinality Integer Columns:** `SourceOnlyPreprocessor.fit()` identifies numerical columns via `pd.api.types.is_numeric_dtype()`, so low-cardinality integer-coded columns (e.g., `day` in `tabfs_electricity`, binary/count columns in `tabfs_eyemovements`, `education-num` in `adult_income`) are treated as numerical.
- **`scikit-learn` Version Warning:** Saved Stage 1 `.joblib` checkpoints were serialized under `scikit-learn 1.9.0` and emit `InconsistentVersionWarning` when unpickled under `1.9.1`.
- **`tracemalloc` Scope:** `peak_mem_mb` in `evaluation/metrics.py` measures Python heap allocations during `predict_proba()` via `tracemalloc`, excluding native C++/CUDA allocations inside XGBoost/LightGBM/PyTorch.
- **Model-Specific Behavior Under Multi-Feature Shifts:** Under severe `multi_feature` shifts, tree ensembles can collapse to constant predictions on some datasets (e.g., `tabfs_electricity`) or exhibit sensitivity to stochastic categorical resampling, whereas `MLP` with continuous one-hot blending shows strong, smooth recovery.

---

## 5. Documentation & Commit Log

- [Stage 1 Implementation Plan (Weeks 1–4)](docs/stage_1_implementation_plan_weeks_1_4_benchmark_setup_shift_generation_baselines.md)
- [Stage 1 Week 3 Dataset Profiling & Baseline Summary](docs/stage1_week3_profiling_and_baseline_summary.md)

| Commit | Date | Milestone | Summary |
|---|---|---|---|
| `6ead513` | 2026-12-15 | Stage 1 (Weeks 1–4) | Benchmark setup, shift generation, frozen baselines, and profiling summary |
| `45367cd` | 2026-12-15 | Stage 2 – Week 5 | Added `distribution_shift.py`, `feature_importance.py`, Week 5 tests, and dry-run artifacts |
| `bfafbfe` | 2026-12-15 | Repo Organization | Moved implementation `.md` docs to `docs/` and added `README.md` |
| `80d4218` | 2026-12-16 | Stage 2 – Week 5 Full & Week 6 Engine | Completed 5-seed Week 5 precompute, Week 6 RAFA engine with deadzones, pilot/full runners, and `tabfs_heart` 5-seed check |
| `279d42c` | 2026-12-16 | Documentation & Hygiene | Updated `README.md` with RAFA math (`math` blocks), anti-leakage rules, reproducibility workflow, and `.gitignore` secret exclusions |
| *(current)* | 2026-12-19 | Stage 2 – Week 6 Full (6 Datasets × 5 Seeds) | Merged all 6 datasets × 5 seeds into `2026-12-16_week6_full_6ds_5seeds/` (`14,400` rows, `0` NaNs/Infs), ran cross-dataset `MLP` vs. tree & clean `FAR` audits, saved `week7_handoff_summary.{csv,json}`, and updated `README.md` |
