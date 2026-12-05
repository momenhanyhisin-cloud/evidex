"""Evaluation metrics and fold assignment, implemented directly.

Every number this project quotes has to be re-derivable from arrays of integers,
so the metrics are written here rather than imported from a library.

`cv.py` assigns folds in two modes:

    stratified_kfold   random folds, stratified by label — the usual protocol
    grouped_kfold      folds that never split one source document across the split

The second one exists because the first was suspect. In a synthetic set every
contradictory claim is a perturbation of its own evidence sentence, so a random
split can put that sentence in train and its perturbation in test. The model then
learns "this is the sentence I saw" instead of "is this evidence". The W3 report
prints both protocols side by side.
"""

from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ metrics

def confusion_matrix(y_true, y_pred, labels) -> np.ndarray:
    labels = list(labels)
    index = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if int(t) in index and int(p) in index:
            cm[index[int(t)], index[int(p)]] += 1
    return cm


def per_class_prf(cm: np.ndarray, labels) -> dict:
    labels = list(labels)
    out = {}
    for i, lab in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        out[lab] = {
            "support": int(cm[i, :].sum()),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
    return out


def macro_f1(y_true, y_pred, labels) -> float:
    cm = confusion_matrix(y_true, y_pred, labels)
    prf = per_class_prf(cm, labels)
    return float(np.mean([v["f1"] for v in prf.values()]))


def accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred)) if len(y_true) else 0.0


def summarize(y_true, y_pred, labels) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels)
    return {
        "n": int(len(y_true)),
        "accuracy": round(accuracy(y_true, y_pred), 6),
        "macro_f1": round(float(np.mean([v["f1"] for v in per_class_prf(cm, labels).values()])), 6),
        "per_class": per_class_prf(cm, labels),
        "confusion": cm.tolist(),
        "labels": [int(x) for x in labels],
    }


def majority_baseline(y_true, labels) -> dict:
    """Always predict the most frequent label."""
    counts = {lab: 0 for lab in labels}
    for y in y_true:
        counts[int(y)] = counts.get(int(y), 0) + 1
    top = max(counts, key=counts.get)
    pred = np.full(len(y_true), top)
    return summarize(y_true, pred, labels)


# ------------------------------------------------------------------ folds

def stratified_kfold(y, k: int, seed: int = 0):
    """Random folds with roughly equal class proportions."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    buckets: dict[int, list[int]] = {}
    for i, label in enumerate(y):
        buckets.setdefault(int(label), []).append(i)

    fold_of = np.empty(len(y), dtype=int)
    for label, idx in buckets.items():
        idx = list(idx)
        rng.shuffle(idx)
        for position, i in enumerate(idx):
            fold_of[i] = position % k

    for f in range(k):
        yield np.where(fold_of != f)[0], np.where(fold_of == f)[0]


def grouped_kfold(y, groups, k: int, seed: int = 0):
    """Folds that keep every member of a group on the same side.

    Groups are shuffled once and dealt round-robin, so the split is deterministic.
    A group bigger than one fold's share can make a fold larger than 1/k; that is
    reported rather than hidden by splitting the group anyway.
    """
    y = np.asarray(y)
    groups = list(groups)
    if len(groups) != len(y):
        raise ValueError("groups and labels must have the same length")

    uniq: list = []
    index_of: dict = {}
    for g in groups:
        if g not in index_of:
            index_of[g] = len(uniq)
            uniq.append(g)

    rng = np.random.default_rng(seed)
    order = np.arange(len(uniq))
    rng.shuffle(order)

    group_fold = {g: int(pos % k) for pos, g in zip(order, uniq)}
    fold_of = np.array([group_fold[g] for g in groups], dtype=int)

    for f in range(k):
        yield np.where(fold_of != f)[0], np.where(fold_of == f)[0]


def leaked_groups(train_idx, test_idx, groups) -> int:
    """How many groups appear on both sides. Must be 0 for a grouped split."""
    groups = list(groups)
    left = {groups[i] for i in train_idx}
    right = {groups[i] for i in test_idx}
    return len(left & right)
