"""Detection-quality evaluation for lower-is-more-anomalous FPOF scores."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def split_validation_test(labels: np.ndarray, *, validation_fraction: float = 0.40,
                          seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic stratified validation/test split."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    validation: list[int] = []
    test: list[int] = []
    for class_value in (0, 1):
        indices = np.flatnonzero(labels == class_value)
        if len(indices) < 2:
            raise ValueError("Need at least two samples from each class for validation/test evaluation")
        indices = rng.permutation(indices)
        n_val = min(max(1, int(round(len(indices) * validation_fraction))), len(indices) - 1)
        validation.extend(indices[:n_val].tolist())
        test.extend(indices[n_val:].tolist())
    return np.asarray(validation, dtype=np.int64), np.asarray(test, dtype=np.int64)


def evaluate_fpof(scores: np.ndarray, labels: np.ndarray, *, validation_fraction: float = 0.40,
                  seed: int = 123) -> dict[str, float]:
    """Tune a score threshold on validation data and report held-out metrics.

    FPOF is a normality score, so its negation is used as anomaly confidence.
    The threshold is selected to maximize validation F1; test labels are not
    used for threshold selection.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    if scores.ndim != 1 or labels.ndim != 1 or len(scores) != len(labels):
        raise ValueError("scores and labels must be one-dimensional arrays of equal length")
    if not np.isfinite(scores).all():
        raise ValueError("FPOF scores contain non-finite values")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Detection evaluation requires both labels 0 and 1")

    val_idx, test_idx = split_validation_test(labels, validation_fraction=validation_fraction, seed=seed)
    # Candidate cutoffs between distinct validation scores; anomaly iff score < threshold.
    unique = np.unique(scores[val_idx])
    if len(unique) == 1:
        candidates = np.array([unique[0], np.nextafter(unique[0], np.inf)], dtype=np.float64)
    else:
        midpoints = (unique[:-1] + unique[1:]) / 2.0
        # Include thresholds that predict none or all validation rows as anomalies.
        candidates = np.concatenate(([np.nextafter(unique[0], -np.inf)],
                                     midpoints,
                                     [np.nextafter(unique[-1], np.inf)]))
    best_threshold = float(candidates[0])
    best_f1 = -1.0
    for threshold in candidates:
        prediction = (scores[val_idx] < threshold).astype(np.int8)
        current_f1 = f1_score(labels[val_idx], prediction, zero_division=0)
        if current_f1 > best_f1:
            best_f1 = float(current_f1)
            best_threshold = float(threshold)

    test_prediction = (scores[test_idx] < best_threshold).astype(np.int8)
    anomaly_confidence = -scores[test_idx]
    return {
        "validation_samples": float(len(val_idx)),
        "test_samples": float(len(test_idx)),
        "validation_best_f1": float(best_f1),
        "selected_fpof_threshold": best_threshold,
        "test_roc_auc": float(roc_auc_score(labels[test_idx], anomaly_confidence)),
        "test_pr_auc": float(average_precision_score(labels[test_idx], anomaly_confidence)),
        "test_precision": float(precision_score(labels[test_idx], test_prediction, zero_division=0)),
        "test_recall": float(recall_score(labels[test_idx], test_prediction, zero_division=0)),
        "test_f1": float(f1_score(labels[test_idx], test_prediction, zero_division=0)),
        "test_anomaly_prevalence": float(labels[test_idx].mean()),
    }
