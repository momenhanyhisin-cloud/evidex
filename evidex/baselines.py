"""Three baselines for the W4 comparison, defined on the binary slice.

The task is four-way, but a BM25 score cannot produce four classes. Comparing a
4-class model to a 1-D score on macro-F1 would be meaningless, so the baselines
answer the question that matters: is this sentence SUPPORT for the claim, or not?

    B1  pure BM25        threshold on bm25_norm (1.0: any lexical match)
    B2  pure rules       any conflict flag -> not SUPPORT
    B3  uncalibrated LR  SUPPORT column, threshold chosen in-sample (deliberately
                         generous: it isolates the calibration step)
"""

from __future__ import annotations

import numpy as np

CONFLICT_FEATURES = ("num_conflict", "neg_diff", "quant_diff")


def rule_is_support(features: np.ndarray, names: list[str]) -> np.ndarray:
    """B2: no conflict flag anywhere -> treat as SUPPORT."""
    conflict = np.zeros(len(features), dtype=bool)
    for name in CONFLICT_FEATURES:
        col = features[:, names.index(name)]
        conflict |= (col > 0) if name != "neg_diff" else (np.abs(col) > 0)
    return ~conflict


def bm25_scores(features: np.ndarray, names: list[str]) -> np.ndarray:
    return features[:, names.index("bm25_norm")]


def best_threshold(scores: np.ndarray, positive: np.ndarray) -> float:
    """Threshold maximising F1 on the given scores (B3, deliberately in-sample)."""
    order = np.argsort(-scores)
    s, p = scores[order], positive[order]
    tp = np.cumsum(p)
    fp = np.cumsum(~p)
    f1 = 2 * tp / (2 * tp + fp + (p.sum() - tp))
    best = int(np.argmax(f1))
    return float(s[best])


def threshold_predict(scores: np.ndarray, threshold: float) -> np.ndarray:
    return scores >= threshold


def binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": round(precision, 6), "recall": round(recall, 6),
            "f1": round(f1, 6), "accuracy": round((tp + tn) / len(y_true), 6),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}
