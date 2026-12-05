"""W4: calibration, the 5% FPR operating point, and three baselines.

Calibration is fitted inside each outer training split, on inner out-of-fold
logits, so the outer test fold never touches the Platt parameters.

The outer protocol is leave-one-document-out, same as W3.

Usage:
    python scripts/train_w4.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from evidex import baselines, calibration as cal, cv  # noqa: E402
from evidex.model import OvRLogistic, StandardScaler  # noqa: E402
from train_w3 import LABEL_TO_INT, LABELS, design_matrix, group_keys, load_jsonl  # noqa: E402


def fit_outer(X_train, y_train, docs_train, X_test, lam: float, k_inner: int, seed: int):
    """Return (calibrated probs, uncalibrated probs) for X_test."""
    logits_oof = np.zeros((len(y_train), len(LABELS)))
    for tr, te in cv.grouped_kfold(y_train, docs_train, k_inner, seed):
        if len(te) == 0 or len(tr) == 0:
            continue
        scaler = StandardScaler().fit(X_train[tr])
        model = OvRLogistic(lam=lam).fit(scaler.transform(X_train[tr]), y_train[tr])
        logits_oof[te] = model.decision_function(scaler.transform(X_train[te]))
    platt = cal.PlattScaler().fit(logits_oof, y_train, LABELS)

    scaler = StandardScaler().fit(X_train)
    model = OvRLogistic(lam=lam).fit(scaler.transform(X_train), y_train)
    logits_test = model.decision_function(scaler.transform(X_test))
    return platt.transform(logits_test), cal.softmax_norm(logits_test)


def bootstrap_macro_f1(y, pred, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        vals.append(cv.macro_f1(y[idx], pred[idx], LABELS))
    return [round(float(np.quantile(vals, 0.025)), 6), round(float(np.quantile(vals, 0.975)), 6)]


def paired_bootstrap_f1(y_true, p_a, p_b, n_boot=1000, seed=0):
    """Paired bootstrap of a binary F1 difference (a minus b) on the same rows."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        fa = baselines.binary_prf(y_true[idx], p_a[idx])["f1"]
        fb = baselines.binary_prf(y_true[idx], p_b[idx])["f1"]
        diffs.append(fa - fb)
    diffs = np.asarray(diffs)
    p_two = 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {"diff": round(float(np.mean(diffs)), 6),
            "ci95": [round(float(np.quantile(diffs, 0.025)), 6),
                     round(float(np.quantile(diffs, 0.975)), 6)],
            "p_bootstrap_two_sided": round(min(1.0, p_two), 4)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus.sample.jsonl"))
    ap.add_argument("--synth", default=str(ROOT / "data" / "synth.jsonl"))
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "results" / "w4_metrics.json"))
    args = ap.parse_args(argv)

    corpus = load_jsonl(Path(args.corpus))
    pairs = load_jsonl(Path(args.synth))
    X = design_matrix(pairs, corpus)
    y = np.array([LABEL_TO_INT[p["label"]] for p in pairs])
    docs = np.array(group_keys(pairs, corpus), dtype=object)

    P_cal = np.zeros((len(y), len(LABELS)))
    P_un = np.zeros((len(y), len(LABELS)))
    for train_idx, test_idx in cv.grouped_kfold(y, docs, len(set(docs)), args.seed):
        if len(test_idx) == 0:
            continue
        pc, pu = fit_outer(X[train_idx], y[train_idx], docs[train_idx], X[test_idx],
                           args.lam, args.inner_folds, args.seed)
        P_cal[test_idx] = pc
        P_un[test_idx] = pu

    pred_cal = np.argmax(P_cal, axis=1)
    pred_un = np.argmax(P_un, axis=1)

    out = {
        "n_pairs": int(len(y)),
        "n_docs": int(len(set(docs))),
        "lam": args.lam,
        "inner_folds": args.inner_folds,
        "seed": args.seed,
        "calibrated": {
            "macro_f1": round(cv.macro_f1(y, pred_cal, LABELS), 6),
            "accuracy": round(cv.accuracy(y, pred_cal), 6),
            "ece": round(cal.ece(P_cal, y), 6),
            "brier": round(cal.brier(P_cal, y, LABELS), 6),
            "precision_at_5fpr": cal.macro_precision_at_fpr(P_cal, y, LABELS, 0.05),
            "per_class": cv.per_class_prf(cv.confusion_matrix(y, pred_cal, LABELS), LABELS),
            "confusion": cv.confusion_matrix(y, pred_cal, LABELS).tolist(),
        },
        "uncalibrated": {
            "macro_f1": round(cv.macro_f1(y, pred_un, LABELS), 6),
            "accuracy": round(cv.accuracy(y, pred_un), 6),
            "ece": round(cal.ece(P_un, y), 6),
            "brier": round(cal.brier(P_un, y, LABELS), 6),
            "precision_at_5fpr": cal.macro_precision_at_fpr(P_un, y, LABELS, 0.05),
        },
        "reliability": dict(zip(("centres", "acc_calibrated", "conf_calibrated", "counts"),
                                cal.reliability_bins(P_cal, y))),
        "reliability_uncalibrated": dict(zip(("acc", "conf"),
                                             cal.reliability_bins(P_un, y)[1:3])),
        "bootstrap_ci_macro_f1": bootstrap_macro_f1(y, pred_cal),
    }
    out["delta_ece"] = round(out["calibrated"]["ece"] - out["uncalibrated"]["ece"], 6)
    out["delta_brier"] = round(out["calibrated"]["brier"] - out["uncalibrated"]["brier"], 6)

    positive = (y == 0)
    s_bm25 = baselines.bm25_scores(X, F_NAMES)
    b1 = baselines.threshold_predict(s_bm25, 1.0 - 1e-9)
    b2 = baselines.rule_is_support(X, F_NAMES)
    s3 = P_un[:, 0]
    b3 = baselines.threshold_predict(s3, baselines.best_threshold(s3, positive))
    c0 = P_cal[:, 0]
    b_cal = baselines.threshold_predict(c0, baselines.best_threshold(c0, positive))
    out["binary_support_slice"] = {
        "calibrated_lr": baselines.binary_prf(positive, b_cal),
        "uncalibrated_lr": baselines.binary_prf(positive, b3),
        "B1_bm25_at_1": baselines.binary_prf(positive, b1),
        "B2_rules": baselines.binary_prf(positive, b2),
    }
    out["paired_vs_baselines"] = {
        "B1_bm25": paired_bootstrap_f1(positive, b_cal, b1, seed=args.seed),
        "B2_rules": paired_bootstrap_f1(positive, b_cal, b2, seed=args.seed),
        "B3_uncalibrated_threshold": paired_bootstrap_f1(positive, b_cal, b3, seed=args.seed),
    }
    out["bonferroni_alpha"] = round(0.05 / 3, 6)

    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"calibrated   macro_f1 {out['calibrated']['macro_f1']:.4f}  ece {out['calibrated']['ece']:.4f}"
          f"  brier {out['calibrated']['brier']:.4f}")
    print(f"uncalibrated macro_f1 {out['uncalibrated']['macro_f1']:.4f}  ece {out['uncalibrated']['ece']:.4f}"
          f"  brier {out['uncalibrated']['brier']:.4f}")
    print(f"p@5%FPR cal {out['calibrated']['precision_at_5fpr']['macro_precision']:.4f}"
          f"  uncal {out['uncalibrated']['precision_at_5fpr']['macro_precision']:.4f}")
    for k, v in out["binary_support_slice"].items():
        print(f"{k:22s} f1 {v['f1']:.4f}  prec {v['precision']:.4f}  rec {v['recall']:.4f}")
    return 0


F_NAMES = ["num_match", "num_conflict", "neg_diff", "quant_diff", "entity_overlap",
           "entity_conflict", "causal_diff", "modal_diff", "para_distance", "len_norm",
           "bm25_norm", "time_conflict"]


if __name__ == "__main__":
    sys.exit(main())
