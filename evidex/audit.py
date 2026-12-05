"""Human-readable audit trail for a BM25 ranking.

The point of the project: a ranking should be checkable by hand. This module
turns :meth:`BM25.explain` into text a reviewer can argue with.
"""

from __future__ import annotations

from .bm25 import BM25, Hit


def format_explanation(expl: dict, width: int = 9) -> str:
    head = (
        f"{expl['doc_id']}  score={expl['score']:.4f}  "
        f"(dl={expl['doc_len']}, avgdl={expl['avgdl']}, k1={expl['k1']}, b={expl['b']})"
    )
    lines = [head, "-" * len(head)]
    for row in expl["terms"]:
        lines.append(
            f"  {row['term']!r:<{width}} tf={row['tf']:<3} df={row['df']:<3} "
            f"idf={row['idf']:.4f}  norm={row['length_norm']:.4f}  -> {row['contribution']:+.4f}"
        )
    lines.append(f"  {'total':<{width}} {expl['score']:+.4f}")
    return "\n".join(lines)


def trace_query(bm25: BM25, query: str, k: int = 5) -> str:
    hits = bm25.search(query, k=k, explain=True)
    if not hits:
        return f"query {query!r}: no document shares a term with the query"
    blocks = [f"query {query!r}  -> {len(hits)} hit(s)"]
    for rank, hit in enumerate(hits, start=1):
        blocks.append(f"\n[{rank}] " + format_explanation(bm25.explain(query, hit.doc_id)))
    return "\n".join(blocks)


def summarize(hit: Hit, top_n: int = 3) -> str:
    top = sorted(hit.contributions.items(), key=lambda kv: -kv[1])[:top_n]
    return ", ".join(f"{t}({v:+.3f})" for t, v in top)


__all__ = ["format_explanation", "trace_query", "summarize"]
