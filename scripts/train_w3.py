"""W3: does the twelve-feature model beat a BM25 threshold, and by how much?

Two protocols are run on purpose.

    random   stratified k-fold over pairs — the usual setup
    grouped  leave-one-document-out, so a claim is never tested on the document
             that supplied its evidence sentence

The `grouped` row is the one that should answer the research question. The
`random` row is reported because it is what most papers do, and because the gap
between the two is itself a result.

Usage:
    python scripts/train_w3.py
    python scripts/train_w3.py --drop bm25_norm --out results/w3_metrics_nobm25.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from evidex import cv, features as F  # noqa: E402
from evidex.bm25 import BM25  # noqa: E402
from evidex.index import InvertedIndex  # noqa: E402
from evidex.model import OvRLogistic, StandardScaler  # noqa: E402

LABEL_TO_INT = {"SUPPORT": 0, "CONTRADICT": 1, "INSUFFICIENT": 2, "IRRELEVANT": 3}
LABELS = [0, 1, 2, 3]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_bm25(corpus: list[dict]) -> tuple[BM25, float]:
    index = InvertedIndex(tokenizer="char_bigrams")
    for row in corpus:
        index.add(f"{row['doc_id']}:{row['sent_id']}", row["text"])
    avg_len = sum(len(r["text"]) for r in corpus) / len(corpus)
    return BM25(index), avg_len


def group_keys(pairs: list[dict], corpus: list[dict]) -> list[str]:
    """Group id = the document that supplies the evidence sentence.

    Leave-one-document-out is the honest test here: a claim and the sentence it
    was built from always live in the same document, so document-level folds can
    never test a perturbation on its own source. A text-level union-find merges
    every document into one component through the IRRELEVANT pairs, which leaves
    folds too coarse to say anything (18 docs collapse to 3 components).
    """
    doc_of = {row["text"]: row["doc_id"] for row in corpus}
    return [doc_of.get(p["sentence"], "?") for p in pairs]


def design_matrix(pairs: list[dict], corpus: list[dict]) -> np.ndarray:
    bm25, avg_len = build_bm25(corpus)
    key_by_text = {r["text"]: f"{r['doc_id']}:{r['sent_id']}" for r in corpus}
    row_by_text = {r["text"]: r for r in corpus}
    rows = []
    for p in pairs:
        scores = {h.doc_id: h.score for h in bm25.search(p["claim"], k=bm25.index.n_docs)}
        best = max(scores.values()) if scores else 0.0
        sent_row = row_by_text.get(p["sentence"], {})
        claim_row = row_by_text.get(p["claim"], sent_row)
        ctx = {
            "avg_sentence_len": avg_len,
            "bm25_raw": scores.get(key_by_text.get(p["sentence"], ""), 0.0),
            "bm25_max": best,
            "claim_doc": claim_row.get("doc_id"),
            "sent_doc": sent_row.get("doc_id"),
            "claim_para": claim_row.get("para"),
            "sent_para": sent_row.get("para"),
        }
        rows.append([F.extract(p["claim"], p["sentence"], ctx)[n] for n in F.FEATURE_NAMES])
    return np.asarray(rows, dtype=float)


def run_protocol(X, y, folds, lam: float) -> dict:
    oof = np.full(len(y), -1)
    per_fold = []
    for train_idx, test_idx in folds:
        if len(test_idx) == 0:
            per_fold.append({"n_train": int(len(train_idx)), "n_test": 0,
                             "macro_f1": None, "accuracy": None})
            continue
        scaler = StandardScaler().fit(X[train_idx])
        model = OvRLogistic(lam=lam)
        model.fit(scaler.transform(X[train_idx]), y[train_idx])
        pred = model.predict(scaler.transform(X[test_idx]))
        oof[test_idx] = pred
        per_fold.append({
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "macro_f1": round(cv.macro_f1(y[test_idx], pred, LABELS), 6),
            "accuracy": round(cv.accuracy(y[test_idx], pred), 6),
        })
    return {"overall": cv.summarize(y, oof, LABELS), "folds": per_fold, "oof": oof}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus.sample.jsonl"))
    ap.add_argument("--synth", default=str(ROOT / "data" / "synth.jsonl"))
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop", default="", help="comma-separated feature names to remove")
    ap.add_argument("--out", default=str(ROOT / "results" / "w3_metrics.json"))
    args = ap.parse_args(argv)

    corpus = load_jsonl(Path(args.corpus))
    pairs = load_jsonl(Path(args.synth))
    X = design_matrix(pairs, corpus)
    dropped = [d for d in args.drop.split(",") if d]
    keep = [i for i, n in enumerate(F.FEATURE_NAMES) if n not in dropped]
    X = X[:, keep]
    used = [F.FEATURE_NAMES[i] for i in keep]
    y = np.array([LABEL_TO_INT[p["label"]] for p in pairs])
    groups = group_keys(pairs, corpus)

    random_run = run_protocol(X, y, list(cv.stratified_kfold(y, args.folds, args.seed)), args.lam)
    grouped_run = run_protocol(X, y, list(cv.grouped_kfold(y, groups, args.folds, args.seed)), args.lam)
    leaked = [cv.leaked_groups(tr, te, groups)
              for tr, te in cv.grouped_kfold(y, groups, args.folds, args.seed)]

    per_generator = {}
    for g in sorted({p["generator"] for p in pairs}):
        idx = [i for i, p in enumerate(pairs) if p["generator"] == g]
        per_generator[g] = {
            "n": len(idx),
            "grouped_accuracy": round(float(np.mean(grouped_run["oof"][idx] == y[idx])), 6),
        }

    out = {
        "n_pairs": len(pairs),
        "n_groups": len(set(groups)),
        "n_features": X.shape[1],
        "feature_names": used,
        "dropped": dropped,
        "lam": args.lam,
        "seed": args.seed,
        "label_counts": {str(k): int(np.sum(y == k)) for k in LABELS},
        "random_folds": {k: v for k, v in random_run.items() if k != "oof"},
        "grouped_folds": {k: v for k, v in grouped_run.items() if k != "oof"},
        "grouped_split_leaked_groups": leaked,
        "majority_baseline": cv.majority_baseline(y, LABELS),
        "per_generator_grouped_accuracy": per_generator,
        "delta_macro_f1_random_minus_grouped": round(
            random_run["overall"]["macro_f1"] - grouped_run["overall"]["macro_f1"], 6),
    }
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"pairs {len(pairs)}  groups {len(set(groups))}  features {X.shape[1]}")
    for name, run in (("random", random_run), ("grouped", grouped_run)):
        o = run["overall"]
        print(f"{name:8s} macro_f1 {o['macro_f1']:.4f}  acc {o['accuracy']:.4f}")
    print(f"majority macro_f1 {out['majority_baseline']['macro_f1']:.4f}")
    print(f"leaked groups per fold {leaked}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
