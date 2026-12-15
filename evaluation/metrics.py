"""Classification, probability calibration, and inference efficiency metrics."""

from __future__ import annotations

import time
import tracemalloc
from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def compute_ece(y_true: np.ndarray, y_probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (15 uniform bins) for binary or multiclass."""
    if y_probs.ndim == 2 and y_probs.shape[1] == 2:
        confidences = y_probs[:, 1]
        preds = (confidences >= 0.5).astype(int)
        # Standard binary ECE bins positive-class probability against positive frequency
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = len(y_true)
        for i in range(n_bins):
            if i == n_bins - 1:
                mask = (confidences >= bins[i]) & (confidences <= bins[i + 1])
            else:
                mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
            if np.any(mask):
                bin_acc = float(np.mean(y_true[mask] == preds[mask]))
                bin_conf = float(np.mean(np.where(preds[mask] == 1, confidences[mask], 1.0 - confidences[mask])))
                ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
        return float(ece)

    # Multiclass top-label confidence ECE
    confidences = np.max(y_probs, axis=1)
    preds = np.argmax(y_probs, axis=1)
    accuracies = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (confidences >= bins[i]) & (confidences <= bins[i + 1])
        else:
            mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(
                float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask]))
            )
    return float(ece)


def compute_brier(y_true: np.ndarray, y_probs: np.ndarray, num_classes: int) -> float:
    """Compute Brier score for binary or multiclass probability predictions."""
    if num_classes == 2:
        return float(brier_score_loss(y_true, y_probs[:, 1]))
    y_onehot = label_binarize(y_true, classes=list(range(num_classes)))
    return float(np.mean(np.sum((y_probs - y_onehot) ** 2, axis=1)))


def evaluate_frozen_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    n_bins: int = 15,
) -> Dict[str, float]:
    """Evaluate discrimination, calibration, latency (ms/1k), and peak memory (MB)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    probs = model.predict_proba(X)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 * (1000.0 / max(len(X), 1))
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    preds = np.argmax(probs, axis=1)
    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    balanced_acc = float(balanced_accuracy_score(y, preds))

    if num_classes == 2:
        auroc = float(roc_auc_score(y, probs[:, 1]))
        auprc = float(average_precision_score(y, probs[:, 1]))
    else:
        auroc = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
        y_onehot = label_binarize(y, classes=list(range(num_classes)))
        auprc = float(average_precision_score(y_onehot, probs, average="macro"))

    brier = compute_brier(y, probs, num_classes=num_classes)
    ece = compute_ece(y, probs, n_bins=n_bins)

    return {
        "macro_f1": macro_f1,
        "balanced_acc": balanced_acc,
        "auroc": auroc,
        "auprc": auprc,
        "brier": brier,
        "ece": ece,
        "latency_ms_per_1k": float(elapsed_ms),
        "peak_mem_mb": float(peak_bytes / (1024.0 * 1024.0)),
    }
