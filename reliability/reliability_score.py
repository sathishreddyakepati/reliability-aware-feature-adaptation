"""Risk score aggregation, reliability gating, and source-validation eta calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

VALID_RISK_MODES = (
    "full_multiplicative",
    "shift_only",
    "shift_importance",
    "shift_sensitivity",
    "additive",
)
VALID_GATE_SHAPES = ("exponential", "linear", "sigmoid")


@dataclass
class ReliabilityScoreResult:
    """Per-feature risk scores R_j and reliability gates g_j in column order."""

    ordered_cols: List[str]
    risk_scores: Dict[str, float]
    gates: Dict[str, float]
    risk_mode: str
    gate_shape: str
    eta: float
    g_min: float


def compute_discrepancy_deadzones(
    val_discrepancies: Dict[str, float],
    ordered_cols: Sequence[str],
    feature_types: Optional[Dict[str, str]] = None,
    safety_factor: float = 1.5,
    min_tau_num: float = 0.02,
    min_tau_cat: float = 0.002,
) -> Dict[str, float]:
    """Compute source-only noise-floor deadzones tau_j from clean X_val vs X_train."""
    deadzones: Dict[str, float] = {}
    for col in ordered_cols:
        d_val = max(float(val_discrepancies.get(col, 0.0)), 0.0)
        if feature_types is not None and feature_types.get(col) == "categorical":
            min_tau = min_tau_cat
        else:
            min_tau = min_tau_num
        deadzones[col] = float(max(min_tau, safety_factor * d_val))
    return deadzones


def compute_risk_scores(
    discrepancies: Dict[str, float],
    importances: Dict[str, float],
    sensitivities: Dict[str, float],
    ordered_cols: Sequence[str],
    risk_mode: str = "full_multiplicative",
    deadzones: Optional[Dict[str, float]] = None,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute per-feature risk scores R_j for the requested RAFA or ablation mode."""
    if risk_mode not in VALID_RISK_MODES:
        raise ValueError(f"Unknown risk_mode '{risk_mode}'. Expected one of {VALID_RISK_MODES}.")

    if deadzones is not None:
        d_vals = np.array(
            [max(0.0, float(discrepancies[c]) - float(deadzones.get(c, 0.0))) for c in ordered_cols],
            dtype=np.float64,
        )
    else:
        d_vals = np.array([max(float(discrepancies[c]), 0.0) for c in ordered_cols], dtype=np.float64)
    i_vals = np.array([max(float(importances[c]), 0.0) for c in ordered_cols], dtype=np.float64)
    s_vals = np.array([max(float(sensitivities[c]), 0.0) for c in ordered_cols], dtype=np.float64)

    if risk_mode == "full_multiplicative":
        r_vals = d_vals * i_vals * s_vals
    elif risk_mode == "shift_only":
        r_vals = d_vals
    elif risk_mode == "shift_importance":
        r_vals = d_vals * i_vals
    elif risk_mode == "shift_sensitivity":
        r_vals = d_vals * s_vals
    else:  # "additive"
        max_d = float(np.max(d_vals)) if len(d_vals) > 0 else 0.0
        d_norm = d_vals / (max_d + eps) if max_d > 0.0 else np.zeros_like(d_vals)
        r_vals = (d_norm + i_vals + s_vals) / 3.0

    return {col: float(r) for col, r in zip(ordered_cols, r_vals)}


def compute_gates(
    risk_scores: Dict[str, float],
    ordered_cols: Sequence[str],
    eta: float = 1.0,
    g_min: float = 0.05,
    gate_shape: str = "exponential",
) -> Dict[str, float]:
    """Map risk scores R_j to reliability gates g_j strictly in [g_min, 1.0]."""
    if gate_shape not in VALID_GATE_SHAPES:
        raise ValueError(f"Unknown gate_shape '{gate_shape}'. Expected one of {VALID_GATE_SHAPES}.")
    if not (0.0 <= g_min <= 1.0):
        raise ValueError(f"g_min must be in [0, 1], got {g_min}.")

    r_vals = np.array([max(float(risk_scores[c]), 0.0) for c in ordered_cols], dtype=np.float64)

    if gate_shape == "exponential":
        g_vals = g_min + (1.0 - g_min) * np.exp(-eta * r_vals)
    elif gate_shape == "linear":
        g_vals = 1.0 - eta * r_vals
    else:  # "sigmoid" -> 1.0 at R_j=0, monotonically decays toward g_min as R_j grows
        scaled = np.clip(eta * r_vals, 0.0, 500.0)
        g_vals = g_min + (1.0 - g_min) * (2.0 / (1.0 + np.exp(scaled)))

    g_vals = np.clip(g_vals, g_min, 1.0)
    return {col: float(g) for col, g in zip(ordered_cols, g_vals)}


def compute_reliability_scores(
    discrepancies: Dict[str, float],
    importances: Dict[str, float],
    sensitivities: Dict[str, float],
    ordered_cols: Sequence[str],
    eta: float = 1.0,
    g_min: float = 0.05,
    risk_mode: str = "full_multiplicative",
    gate_shape: str = "exponential",
    deadzones: Optional[Dict[str, float]] = None,
) -> ReliabilityScoreResult:
    """Compute both risk scores R_j and reliability gates g_j in exact column order."""
    cols = list(ordered_cols)
    risks = compute_risk_scores(
        discrepancies=discrepancies,
        importances=importances,
        sensitivities=sensitivities,
        ordered_cols=cols,
        risk_mode=risk_mode,
        deadzones=deadzones,
    )
    gates = compute_gates(
        risk_scores=risks,
        ordered_cols=cols,
        eta=eta,
        g_min=g_min,
        gate_shape=gate_shape,
    )
    return ReliabilityScoreResult(
        ordered_cols=cols,
        risk_scores=risks,
        gates=gates,
        risk_mode=risk_mode,
        gate_shape=gate_shape,
        eta=float(eta),
        g_min=float(g_min),
    )


def calibrate_eta(
    shifted_risk_scores: Iterable[float],
    clean_risk_scores: Iterable[float] | None = None,
    gate_shape: str = "exponential",
    g_min: float = 0.05,
    target_gate: float = 0.5,
    clean_min_gate: float = 0.95,
    eta_grid: Sequence[float] | None = None,
    deadzones: Optional[Dict[str, float]] = None,
) -> float:
    """Select eta on validation shifts so median risky gate ~ target_gate while clean > clean_min_gate.

    When risk scores are computed via compute_risk_scores(..., deadzones=deadzones),
    calibration operates directly on deadzone-adjusted validation risk scores.
    """
    _ = deadzones  # Accepted for explicit deadzone-aware calibration provenance
    if gate_shape not in VALID_GATE_SHAPES:
        raise ValueError(f"Unknown gate_shape '{gate_shape}'. Expected one of {VALID_GATE_SHAPES}.")

    shifted_arr = np.array([float(r) for r in shifted_risk_scores if r > 0.0], dtype=np.float64)
    if len(shifted_arr) == 0:
        return 1.0

    clean_arr = (
        np.array([max(float(r), 0.0) for r in clean_risk_scores], dtype=np.float64)
        if clean_risk_scores is not None
        else np.array([0.0], dtype=np.float64)
    )

    grid = (
        np.asarray(eta_grid, dtype=np.float64)
        if eta_grid is not None
        else np.logspace(-2, 4, 400)
    )

    def _eval_gates(r_arr: np.ndarray, eta_val: float) -> np.ndarray:
        if gate_shape == "exponential":
            g = g_min + (1.0 - g_min) * np.exp(-eta_val * r_arr)
        elif gate_shape == "linear":
            g = 1.0 - eta_val * r_arr
        else:
            scaled = np.clip(eta_val * r_arr, 0.0, 500.0)
            g = g_min + (1.0 - g_min) * (2.0 / (1.0 + np.exp(scaled)))
        return np.clip(g, g_min, 1.0)

    best_eta = float(grid[0])
    best_err = float("inf")
    found_feasible = False

    for eta_val in grid:
        g_clean = _eval_gates(clean_arr, float(eta_val))
        if len(g_clean) > 0 and float(np.min(g_clean)) <= clean_min_gate:
            continue
        g_shift = _eval_gates(shifted_arr, float(eta_val))
        err = abs(float(np.median(g_shift)) - target_gate)
        if not found_feasible or err < best_err:
            found_feasible = True
            best_err = err
            best_eta = float(eta_val)

    if not found_feasible:
        # Fallback: pick eta closest to target_gate on shifted risks
        for eta_val in grid:
            g_shift = _eval_gates(shifted_arr, float(eta_val))
            err = abs(float(np.median(g_shift)) - target_gate)
            if err < best_err:
                best_err = err
                best_eta = float(eta_val)

    return best_eta
