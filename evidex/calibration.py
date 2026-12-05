"""Probability calibration and calibration-aware metrics.

Platt scaling, fitted per one-vs-rest class: p = sigmoid(a * logit + b). The
parameters are estimated on logits the model did not see during training (inner
out-of-fold predictions inside each outer training split), never on the data used
to report the result. Calibrating on the evaluation fold is the standard way to
produce a beautiful ECE that means nothing.

Every metric is computed here, so each number in the W4 report can be recomputed
by hand from the arrays.
"""

from __future__ import annotations

import numpy as np


def _fit_1d_logistic(x: np.ndarray, y: np.ndarray, lr: float = 0.05, epochs: int = 3000):
    """Fit p = sigmoid(a*x + b) by gradient descent. Returns (a, b)."""
    a, b = 1.0, 0.0
    n = len(x)
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-np.clip(a * x + b, -60, 60)))
        g = p - y
        ga = float(np.dot(g, x) / n)
        gb = float(np.mean(g))
        a -= lr * ga
        b -= lr * gb
        if abs(ga) < 1e-10 and abs(gb) < 1e-10:
            break
    return a, b


class PlattScaler:
    """Per-class Platt scaling for one-vs-rest logits."""

    def __init__(self) -> None:
        self.params: list[tuple[float, float]] = []

    def fit(self, logits: np.ndarray, y: np.ndarray, classes: list[int]) -> "PlattScaler":
        self.params = []
        for i, cls in enumerate(classes):
            binary = (y == cls).astype(float)
            x = logits[:, i]
            mean = float(x.mean())
            std = float(x.std()) or 1.0
            a, b = _fit_1d_logistic((x - mean) / std, binary)
            self.params.append((a / std, b - a * mean / std))
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        cols = []
        for i, (a, b) in enumerate(self.params):
            cols.append(1.0 / (1.0 + np.exp(-np.clip(a * logits[:, i] + b, -60, 60))))
        p = np.column_stack(cols)
        denom = p.sum(axis=1, keepdims=True)
        denom[denom == 0.0] = 1.0
        return p / denom


def softmax_norm(logits: np.ndarray) -> np.ndarray:
    """Uncalibrated reference: sigmoid then renormalise, matching predict_proba."""
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))
    denom = p.sum(axis=1, keepdims=True)
    denom[denom == 0.0] = 1.0
    return p / denom


def reliability_bins(probs: np.ndarray, y: np.ndarray, bins: int = 10):
    """(centres, accuracy, confidence, counts) for the top-1 prediction."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    centres, accs, confs, counts = [], [], [], []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & ((conf < hi) if i < bins - 1 else (conf <= hi))
        n = int(mask.sum())
        centres.append(round(float((lo + hi) / 2), 4))
        counts.append(n)
        accs.append(round(float(correct[mask].mean()), 4) if n else 0.0)
        confs.append(round(float(conf[mask].mean()), 4) if n else 0.0)
    return centres, accs, confs, counts


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    _, accs, confs, counts = reliability_bins(probs, y, bins)
    total = sum(counts)
    if not total:
        return 0.0
    return float(sum(c * abs(a - k) for c, a, k in zip(counts, accs, confs)) / total)


def brier(probs: np.ndarray, y: np.ndarray, classes: list[int]) -> float:
    """Multi-class Brier: mean over samples of sum_c (p_c - 1{y=c})^2."""
    onehot = np.zeros_like(probs)
    for i, label in enumerate(y):
        onehot[i, classes.index(int(label))] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def threshold_at_fpr(scores: np.ndarray, positive: np.ndarray, fpr: float = 0.05) -> float:
    """Threshold above which at most `fpr` of the negatives pass.

    Not a quantile. `np.quantile(neg, 1 - fpr)` interpolates between two negatives
    and then `scores >= threshold` lets ties through, so the achieved FPR can land
    above the requested one (0.053 at fpr=0.05 on 200 rows, measured). Counting the
    allowed false positives instead makes the bound exact.
    """
    neg = np.sort(scores[~positive])[::-1]
    if len(neg) == 0:
        return float(scores.max() + 1e-12)
    allowed = int(np.floor(fpr * len(neg)))
    if allowed >= len(neg):
        return float(scores.min())
    return float(neg[allowed]) + 1e-12


def precision_at_fpr(scores: np.ndarray, positive: np.ndarray, fpr: float = 0.05) -> dict:
    thr = threshold_at_fpr(scores, positive, fpr)
    pred = scores >= thr
    tp = int(np.sum(pred & positive))
    fp = int(np.sum(pred & ~positive))
    n_neg = int(np.sum(~positive))
    return {
        "threshold": round(thr, 6),
        "precision": round(tp / (tp + fp), 6) if (tp + fp) else 0.0,
        "achieved_fpr": round(fp / n_neg, 6) if n_neg else 0.0,
        "coverage": round(float(pred.mean()), 6),
        "tp": tp,
        "fp": fp,
    }


def macro_precision_at_fpr(probs: np.ndarray, y: np.ndarray, classes: list[int], fpr: float = 0.05) -> dict:
    per = {str(c): precision_at_fpr(probs[:, i], (y == c), fpr) for i, c in enumerate(classes)}
    return {"macro_precision": round(float(np.mean([v["precision"] for v in per.values()])), 6),
            "per_class": per}


def bootstrap_ci(values, level: float = 0.95, n_boot: int = 1000, seed: int = 0):
    """Percentile bootstrap CI for the mean of `values`."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return None
    means = [float(rng.choice(values, size=len(values), replace=True).mean()) for _ in range(n_boot)]
    lo = float(np.quantile(means, (1 - level) / 2))
    hi = float(np.quantile(means, 1 - (1 - level) / 2))
    return [round(lo, 6), round(hi, 6)]
