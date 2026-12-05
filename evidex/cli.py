"""Command line interface: build an index, query it, inspect one score.

    python -m evidex.cli build data/sample.jsonl --out index.json
    python -m evidex.cli query "guideline" --index index.json --k 3 --explain
    python -m evidex.cli stats --index index.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .audit import trace_query
from .bm25 import BM25
from .index import InvertedIndex


def _read_jsonl(path: str) -> list[dict]:
    records = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_no}: invalid JSON ({exc.msg})") from None
    return records


def cmd_build(args) -> int:
    records = _read_jsonl(args.corpus)
    index = InvertedIndex(tokenizer=args.tokenizer)
    index.add_records(records, id_field=args.id_field, text_field=args.text_field)
    index.save(args.out)
    print(
        f"built {args.out}: {index.n_docs} docs, {index.terms} terms, "
        f"avgdl={index.avgdl:.2f}, tokenizer={index.tokenizer_name}"
    )
    return 0


def cmd_query(args) -> int:
    index = InvertedIndex.load(args.index)
    bm25 = BM25(index, k1=args.k1, b=args.b, dedupe_query=not args.keep_duplicates)
    if args.trace:
        print(trace_query(bm25, args.query, k=args.k))
        return 0
    hits = bm25.search(args.query, k=args.k, explain=args.explain)
    if not hits:
        print("no hits")
        return 0
    for rank, hit in enumerate(hits, start=1):
        extra = ""
        if args.explain and hit.contributions:
            pairs = sorted(hit.contributions.items(), key=lambda kv: -kv[1])
            extra = "  [" + ", ".join(f"{t}:{v:+.3f}" for t, v in pairs[:4]) + "]"
        print(f"{rank:>2}. {hit.score:8.4f}  {hit.doc_id}{extra}")
    return 0


def cmd_stats(args) -> int:
    index = InvertedIndex.load(args.index)
    print(f"docs      : {index.n_docs}")
    print(f"terms     : {index.terms}")
    print(f"avgdl     : {index.avgdl:.3f}")
    print(f"tokenizer : {index.tokenizer_name}")
    if index.doc_len:
        print(f"dl range  : {min(index.doc_len)} .. {max(index.doc_len)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evidex", description="auditable claim/evidence retrieval")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="build an index from a JSONL corpus")
    p_build.add_argument("corpus")
    p_build.add_argument("--out", default="index.json")
    p_build.add_argument("--tokenizer", default="char_bigrams", choices=["char_bigrams", "word"])
    p_build.add_argument("--id-field", default="id")
    p_build.add_argument("--text-field", default="text")
    p_build.set_defaults(func=cmd_build)

    p_query = sub.add_parser("query", help="rank documents for a query")
    p_query.add_argument("query")
    p_query.add_argument("--index", default="index.json")
    p_query.add_argument("--k", type=int, default=10)
    p_query.add_argument("--k1", type=float, default=1.2)
    p_query.add_argument("--b", type=float, default=0.75)
    p_query.add_argument("--explain", action="store_true", help="show top contributing terms")
    p_query.add_argument("--trace", action="store_true", help="print the full per-term audit trail")
    p_query.add_argument("--keep-duplicates", action="store_true", help="do not dedupe query terms")
    p_query.set_defaults(func=cmd_query)

    p_stats = sub.add_parser("stats", help="describe an index")
    p_stats.add_argument("--index", default="index.json")
    p_stats.set_defaults(func=cmd_stats)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
