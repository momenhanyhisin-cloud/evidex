"""Build candidate pairs from the real (arXiv abstract) corpus.

The synthetic set has a known flaw: each label has a deterministic feature
signature, so a model can reach 0.99 by recognising the generator. The real
corpus cannot be solved that way, but it also has no labels. What this script
does is produce the thing that needs labels: for each sentence used as a claim,
the sentences a retriever would actually put in front of a reader, drawn from
*other* documents and from adjacent sentences of the same abstract, with the
evidence span already located.

Nothing here is a label. The output is a candidate set, plus the statistics
needed to argue that the earlier scores were an artefact:

    - how much BM25 score the best candidate gets on real text (the synthetic
      set gave every SUPPORT and every CONTRADICT a bm25_norm of exactly 1.0),
    - how often a claim's terms are actually present in the retrieved sentence
      (span coverage), which is the realistic INSUFFICIENT rate,
    - feature means per retrieval rank, so a reader can see the rank-1 sentence
      does not look like the rank-4 sentence in the way the synthetic set made
      them look.

Usage:
    python scripts/build_real_pairs.py --limit 200
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evidex import bm25, features, spans  # noqa: E402
from evidex.index import build_index  # noqa: E402


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def q(points: list[float], frac: float) -> float:
    if not points:
        return 0.0
    ordered = sorted(points)
    idx = min(len(ordered) - 1, max(0, int(round(frac * (len(ordered) - 1)))))
    return ordered[idx]


def first_corpus() -> Path:
    """Prefer the reference corpus, fall back to the regenerated one.

    A fresh clone has neither; the fetch script produces the second, so the two
    scripts chain without the reader having to know which name is current.
    """
    for name in ("corpus.real.jsonl", "corpus.rebuilt.jsonl"):
        candidate = ROOT / "data" / name
        if candidate.exists():
            return candidate
    return ROOT / "data" / "corpus.real.jsonl"


def _row(i: int, claim: dict, cand: dict, raw: float, top: float, span, channel: str, feats=None) -> dict:
    ctx = {"bm25_raw": raw, "bm25_max": top}
    return {
        "id": f"r{i + 1:04d}",
        "claim": claim["text"],
        "sentence": cand["text"],
        "claim_doc": claim["doc_id"],
        "sent_doc": cand["doc_id"],
        "sent_id": cand["sent_id"],
        "channel": channel,
        "bm25": round(raw, 4),
        "span": span.as_dict() if span else None,
        "features": feats or features.extract(claim["text"], cand["text"], ctx),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=None,
                    help="defaults to data/corpus.real.jsonl, or data/corpus.rebuilt.jsonl "
                         "when only the regenerated corpus is present")
    ap.add_argument("--limit", type=int, default=200, help="how many claims to sample")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--min-chars", type=int, default=60)
    ap.add_argument("--channel", choices=("both", "cross", "same"), default="both",
                    help="cross = other documents (mostly IRRELEVANT by construction); "
                         "same = adjacent sentences of the same abstract (real claim/evidence)")
    ap.add_argument("--out", default=str(ROOT / "annotation" / "real_pairs.jsonl"))
    ap.add_argument("--report", default=str(ROOT / "results" / "real_pairs_report.json"))
    args = ap.parse_args(argv)

    corpus_path = Path(args.corpus) if args.corpus else first_corpus()
    if not corpus_path.exists():
        print("no corpus found; run scripts/fetch_arxiv_corpus.py first "
              "(it writes data/corpus.rebuilt.jsonl)")
        return 2
    rows = load(corpus_path)
    if not rows:
        print(f"{corpus_path} is empty; re-run scripts/fetch_arxiv_corpus.py")
        return 2

    index = build_index([(r["sent_id"] + "@" + r["doc_id"], r["text"]) for r in rows])
    by_key = {r["sent_id"] + "@" + r["doc_id"]: r for r in rows}

    claims = [r for r in rows if len(r["text"]) >= args.min_chars]
    rng = random.Random(args.seed)
    if args.limit and args.limit < len(claims):
        claims = rng.sample(claims, args.limit)

    by_doc: dict[str, list[dict]] = {}
    for r in rows:
        by_doc.setdefault(r["doc_id"], []).append(r)
    for v in by_doc.values():
        v.sort(key=lambda r: r["sent_id"])

    out: list[dict] = []
    coverage_by_rank: dict[int, list[float]] = {}
    bm25_by_rank: dict[int, list[float]] = {}
    for claim in claims:
        hits = bm25.search(index, claim["text"], k=args.k + 8, explain=False)
        top = hits[0].score if hits else 0.0
        picked = 0
        if args.channel in ("both", "same"):
            sibs = by_doc[claim["doc_id"]]
            pos = [r["sent_id"] for r in sibs].index(claim["sent_id"])
            neighbours = [sibs[i] for i in (pos - 1, pos + 1) if 0 <= i < len(sibs)]
            for cand in neighbours:
                hit = bm25.search(index, cand["text"], k=1)
                raw = hit[0].score if hit else 0.0
                span = spans.locate(claim["text"], cand["text"])
                out.append(_row(len(out), claim, cand, raw, top if top else raw, span, "same"))
                coverage_by_rank.setdefault(1, []).append(span.coverage if span else 0.0)
                bm25_by_rank.setdefault(1, []).append((raw / top) if top else 0.0)
        for hit in hits:
            cand = by_key[hit.doc_id]
            if cand["doc_id"] == claim["doc_id"]:
                continue  # same abstract: a claim is never supported by itself
            span = spans.locate(claim["text"], cand["text"])
            ctx = {"bm25_raw": hit.score, "bm25_max": top}
            feats = features.extract(claim["text"], cand["text"], ctx)
            rank = picked + 1
            out.append(_row(len(out), claim, cand, hit.score, top, span, "cross", feats))
            coverage_by_rank.setdefault(rank, []).append(span.coverage if span else 0.0)
            bm25_by_rank.setdefault(rank, []).append(feats["bm25_norm"])
            picked += 1
            if picked >= args.k:
                break

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")

    gold = [r for r in out if r["span"] and r["span"]["coverage"] >= 0.8]
    report = {
        "corpus": {"sentences": len(rows), "documents": len({r["doc_id"] for r in rows}),
                   "langs": dict(Counter(r["lang"] for r in rows)),
                   "mean_chars": round(statistics.mean(len(r["text"]) for r in rows), 2)},
        "pairs": {"n": len(out), "claims": len(claims), "k": args.k,
                  "channels": dict(Counter(r["channel"] for r in out))},
        "overlap_prior": {
            "coverage>=0.8": len(gold),
            "share": round(len(gold) / len(out), 4) if out else 0.0,
            "no_match": sum(1 for r in out if r["span"] is None),
        },
        "by_rank": {
            str(rank): {
                "n": len(coverage_by_rank.get(rank, [])),
                "coverage_mean": round(statistics.mean(coverage_by_rank[rank]), 4) if coverage_by_rank.get(rank) else 0.0,
                "coverage_p90": round(q(coverage_by_rank[rank], 0.9), 4) if coverage_by_rank.get(rank) else 0.0,
                "bm25_norm_mean": round(statistics.mean(bm25_by_rank[rank]), 4) if bm25_by_rank.get(rank) else 0.0,
                "bm25_norm_p10": round(q(bm25_by_rank[rank], 0.1), 4) if bm25_by_rank.get(rank) else 0.0,
            }
            for rank in sorted(coverage_by_rank)
        },
        "feature_means": {
            name: round(statistics.mean(r["features"][name] for r in out), 4) for name in features.FEATURE_NAMES
        } if out else {},
        "note": "No labels. The share of pairs whose claim terms are >=80% present is a prior for how often an INSUFFICIENT verdict should be reachable at all; it is not an accuracy.",
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"claims {len(claims)}  pairs {len(out)}  coverage>=0.8 {report['overlap_prior']['share']}")
    print(json.dumps(report["by_rank"], ensure_ascii=False))
    print(f"-> {args.out}")
    print(f"-> {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
