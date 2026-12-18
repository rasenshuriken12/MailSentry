"""Evaluation helpers. Every number the dashboard shows comes from here,
computed on data the model never trained on."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def confusion_counts(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def classification_metrics(y_true, y_pred, y_score=None, threshold: float | None = None) -> dict:
    counts = confusion_counts(y_true, y_pred)
    tn, fp, fn, tp = counts["tn"], counts["fp"], counts["fn"], counts["tp"]
    total = tn + fp + fn + tp
    n_pos = tp + fn
    n_neg = tn + fp

    out = {
        "threshold": threshold,
        "support": {"total": total, "spam": n_pos, "ham": n_neg},
        "confusion_matrix": counts,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(fp / n_neg, 4) if n_neg else None,
        "false_negative_rate": round(fn / n_pos, 4) if n_pos else None,
        "false_positives": fp,
        "false_negatives": fn,
        "flagged_rate": round((tp + fp) / total, 4) if total else None,
    }
    if y_score is not None and n_pos and n_neg:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
        out["pr_auc"] = round(float(average_precision_score(y_true, y_score)), 4)
        out["brier"] = round(float(brier_score_loss(y_true, y_score)), 4)
    return out


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y_prob)
    if total == 0:
        return 0.0
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if not mask.any():
            continue
        ece += (mask.sum() / total) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return round(float(ece), 4)


def reliability_curve(y_true, y_prob, n_bins: int = 10) -> list[dict]:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    points = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if not mask.any():
            continue
        points.append(
            {
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": int(mask.sum()),
                "mean_predicted": round(float(y_prob[mask].mean()), 4),
                "observed_spam_rate": round(float(y_true[mask].mean()), 4),
            }
        )
    return points


def threshold_sweep(y_true, y_prob, thresholds: list[float]) -> list[dict]:
    """Precision/recall/FPR/review-volume at each threshold.

    Computed on the threshold-tuning split, never on the test split.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n_neg = int((y_true == 0).sum())
    n_pos = int((y_true == 1).sum())
    rows = []
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        rows.append(
            {
                "threshold": round(float(t), 2),
                "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
                "recall": round(tp / n_pos, 4) if n_pos else None,
                "false_positive_rate": round(fp / n_neg, 4) if n_neg else None,
                "flagged_rate": round((tp + fp) / len(y_true), 4),
            }
        )
    return rows
