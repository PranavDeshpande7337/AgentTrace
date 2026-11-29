"""Evaluation metrics for AgentTrace. Headline: benign (0) versus flagged (1 or 2), using the flag score."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


def avg_precision(y, s):
    return average_precision_score(y, s) if y.sum() > 0 else float("nan")


def recall_at_fpr(y, s, fpr: float = 0.05):
    neg, pos = s[y == 0], s[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return float(np.mean(pos > np.quantile(neg, 1 - fpr)))


def at_threshold(y, s, thr: float = 0.5):
    pred = s > thr
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else float("nan")
    return {"precision": precision, "recall": recall, "fpr": fpr, "f1": f1}


def bootstrap(fn, y, s, n: int = 1000, seed: int = 0):
    """95 percent percentile interval over items resampled with replacement."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        v = fn(y[idx], s[idx])
        if not np.isnan(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"), float("nan"))