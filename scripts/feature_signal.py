"""Univariate signal check for the twelve features (W2).

Not a model, and not a retrieval-quality measurement. It answers one question
before W3 spends effort: does each feature, alone, move in a direction that
separates the labels? A feature that does not is either broken or redundant, and
both are worth knowing before it enters a logistic regression.

Usage:
    python scripts/feature_signal.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evidex import features as F  # noqa: E402
from evidex.bm25 import BM25  # noqa: E402
from evidex.index import InvertedIndex  # noqa: E402

LABELS = ("SUPPORT", "CONTRADICT", "INSUFFICIENT", "IRRELEVANT")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_bm25(corpus: list[dict]) -> tuple[BM25, float]:
    index = InvertedIndex(tokenizer="char_bigrams")
    for row in corpus:
        index.add(f"{row['doc_id']}:{row['sent_id']}", row["text"])
    avg_len = sum(len(r["text"]) for r in corpus) / len(corpus)
    return BM25(index), avg_len


def auc(pos: list[float], neg: list[float]) -> float:
    """Probability a positive outranks a negative; ties count half."""
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for a, b in itertools.product(pos, neg):
        wins += 1.0 if a > b else 0.5 if a == b else 0.0
    return wins / (len(pos) * len(neg))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus.sample.jsonl"))
    ap.add_argument("--synth", default=str(ROOT / "data" / "synth.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "feature_signal.json"))
    args = ap.parse_args(argv)

    corpus = load_jsonl(Path(args.corpus))
    pairs = load_jsonl(Path(args.synth))
    bm25, avg_len = build_bm25(corpus)
    key_by_text = {r["text"]: f"{r['doc_id']}:{r['sent_id']}" for r in corpus}
    row_by_text = {r["text"]: r for r in corpus}

    rows = []
    for p in pairs:
        scores = {h.doc_id: h.score for h in bm25.search(p["claim"], k=bm25.index.n_docs)}
        best = max(scores.values()) if scores else 0.0
        sent_row = row_by_text.get(p["sentence"], {})
        # A perturbed claim is derived from its own sentence, so it inherits that
        # sentence's position. Background and irrelevant claims are verbatim
        # sentences, and keep their real position.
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
        rows.append({"label": p["label"], "generator": p["generator"], **F.extract(p["claim"], p["sentence"], ctx)})

    report: dict = {"n_pairs": len(rows), "per_label_mean": {}, "auc": {}}
    for name in F.FEATURE_NAMES:
        report["per_label_mean"][name] = {
            lab: round(sum(r[name] for r in rows if r["label"] == lab)
                       / max(1, sum(1 for r in rows if r["label"] == lab)), 4)
            for lab in LABELS
        }
    for name in F.FEATURE_NAMES:
        con = [r[name] for r in rows if r["label"] == "CONTRADICT"]
        sup = [r[name] for r in rows if r["label"] == "SUPPORT"]
        ine = [r[name] for r in rows if r["label"] == "INSUFFICIENT"]
        report["auc"][name] = {
            "contradict_vs_support": round(auc(con, sup), 4),
            "contradict_vs_insufficient": round(auc(con, ine), 4),
        }

    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"pairs: {len(rows)}")
    print(f"{'feature':<18}" + "".join(f"{lab:>13}" for lab in LABELS))
    for name in F.FEATURE_NAMES:
        print(f"{name:<18}" + "".join(f"{report['per_label_mean'][name][lab]:>13}" for lab in LABELS))
    print()
    print(f"{'feature':<18}{'CON vs SUP':>12}{'CON vs INS':>12}")
    for name in F.FEATURE_NAMES:
        a = report["auc"][name]
        print(f"{name:<18}{a['contradict_vs_support']:>12}{a['contradict_vs_insufficient']:>12}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
