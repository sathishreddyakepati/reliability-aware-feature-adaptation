# RAFA: Reliability-Aware Feature Adaptation

Research codebase for **Reliability-Aware Feature Adaptation (RAFA)** under tabular covariate and feature-level distribution shifts.

## Repository Structure

```text
FeatureShiftResearch/
├── configs/                  # Stage 1 & experiment YAML configurations
├── data/processed/           # Fitted source-only preprocessors (.joblib) & reference stats (.json)
├── docs/                     # Implementation plans, profiling reports, and weekly summaries
├── evaluation/               # Classification, calibration (15-bin ECE, Brier), latency, and memory metrics
├── experiments/              # Experiment runners (Stage 1 baselines, Week 5 precompute, Week 6 pilot & full)
├── models/                   # Frozen base classifiers (RandomForest, XGBoost, LightGBM, PyTorch MLP)
├── preprocessing/            # Stratified 60/20/20 data loaders & source-only feature encoders
├── reliability/              # Stage 2 RAFA: shift discrepancy, importance, sensitivity, deadzone gating & adaptation
├── results/
│   ├── logs/                 # Per-seed evaluation logs (stage1_per_seed.csv)
│   ├── runs/                 # Dated experiment run artifacts & metadata snapshots
│   └── tables/               # Aggregated baseline tables (stage1_baselines.csv)
├── shift_generation/         # Deterministic numerical, categorical, masking, and multi-feature shifts
└── tests/                    # Pytest unit & pipeline tests
```

## Quick Start

```powershell
# Run Stage 1 pipeline tests
.venv\Scripts\python.exe -m pytest tests/test_stage1_pipeline.py -v

# Run Week 5 reliability tests
.venv\Scripts\python.exe -m pytest tests/test_week5_reliability.py -v

# Run Week 6 RAFA engine tests
.venv\Scripts\python.exe -m pytest tests/test_week6_rafa_engine.py -v

# Run Week 5 precompute dry run (adult_income, seed 42)
.venv\Scripts\python.exe experiments/run_week5_precompute.py `
  --datasets adult_income --seeds 42 --n-repeats 10 `
  --out-dir results/runs/2026-12-15_week5_dryrun_seed42/

# Run Week 6 deadzone-enabled pilot (adult_income, seed 42)
.venv\Scripts\python.exe experiments/run_week6_pilot.py `
  --datasets adult_income --seeds 42 `
  --week5-dir results/runs/2026-12-16_week5_full_5seeds/ `
  --out-dir results/runs/2026-12-16_week6_pilot_deadzone_seed42/

# Run Week 6 incremental evaluation (e.g. tabfs_heart, 5 seeds)
.venv\Scripts\python.exe experiments/run_week6_full.py `
  --datasets tabfs_heart --seeds 42 43 44 45 46 `
  --week5-dir results/runs/2026-12-16_week5_full_5seeds/ `
  --out-dir results/runs/2026-12-16_week6_tabfs_heart_5seeds/
```

## Documentation

- [Stage 1 Implementation Plan (Weeks 1–4)](docs/stage_1_implementation_plan_weeks_1_4_benchmark_setup_shift_generation_baselines.md)
- [Stage 1 Week 3 Dataset Profiling & Baseline Summary](docs/stage1_week3_profiling_and_baseline_summary.md)

## Progress & Commit Log

| Commit | Date | Milestone | Summary |
|---|---|---|---|
| `6ead513` | 2026-12-15 | Stage 1 (Weeks 1–4) | Benchmark setup, shift generation, frozen baselines (`stage1_baselines.csv`, `stage1_per_seed.csv`), and profiling summary |
| `45367cd` | 2026-12-15 | Stage 2 – Week 5 | Added `reliability/distribution_shift.py`, `reliability/feature_importance.py`, `tests/test_week5_reliability.py`, and `adult_income` seed 42 dry-run artifacts |
| `bfafbfe` | 2026-12-15 | Repo Organization | Moved implementation `.md` docs to `docs/` and added `README.md` |
| *(current)* | 2026-12-16 | Stage 2 – Week 5 Full & Week 6 Engine | Completed 6-dataset 5-seed Week 5 precompute (`2026-12-16_week5_full_5seeds`), added `perturbation_sensitivity.py`, `reliability_score.py` (with source-only `tau_j` deadzones), `selective_feature_adaptation.py`, `tests/test_week6_rafa_engine.py`, `run_week6_pilot.py`, `run_week6_full.py` (incremental saving), pilot runs, and `tabfs_heart` 5-seed check |
