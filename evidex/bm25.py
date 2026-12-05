"""BM25 with a per-term audit trail.

The only unusual thing here is that scoring returns, for every query term, the
exact contribution it made. That is what makes a ranking reviewable by a human
instead of merely plausible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .index import InvertedIndex
from .text import get_tokenizer


@dataclass
class Hit:
    doc_id: str
    score: float
    contributions: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"doc_id": self.doc_id, "score": round(self.score, 6), "contributions": self.contributions}


class BM25:
    """Okapi BM25 over an :class:`InvertedIndex`.

    ``k1`` controls term-frequency saturation, ``b`` the strength of document
    length normalisation. ``dedupe_query`` collapses repeated query terms, so a
    word repeated twice in a query does not double its weight.
    """

    def __init__(self, index: InvertedIndex, k1: float = 1.2, b: float = 0.75, dedupe_query: bool = True):
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0 <= b <= 1:
            raise ValueError("b must be within [0, 1]")
        self.index = index
        self.k1 = float(k1)
        self.b = float(b)
        self.dedupe_query = dedupe_query
        self._tokenize = get_tokenizer(index.tokenizer_name) if isinstance(index.tokenizer_name, str) else index._tokenize

    # ----------------------------------------------------------------- scoring

    def idf(self, term: str) -> float:
        n = self.index.n_docs
        df = self.index.df(term)
        if n == 0 or df == 0:
            return 0.0
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _norm(self, tf: int, dl: int) -> float:
        if tf <= 0:
            return 0.0
        avgdl = self.index.avgdl
        if avgdl <= 0:
            return 0.0
        denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
        if denom == 0:
            return 0.0
        return tf * (self.k1 + 1.0) / denom

    def query_terms(self, query: str) -> list[str]:
        terms = self._tokenize(query)
        if self.dedupe_query:
            seen: dict[str, None] = {}
            for t in terms:
                seen.setdefault(t, None)
            terms = list(seen)
        return terms

    def score(self, query: str, explain: bool = False) -> dict[str, Hit]:
        """Return ``{doc_id: Hit}`` for every document with a non-zero score."""
        terms = self.query_terms(query)
        if not terms or self.index.n_docs == 0:
            return {}
        hits: dict[int, Hit] = {}
        for term in terms:
            plist = self.index.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for doc_idx, tf in plist.items():
                contribution = idf * self._norm(tf, self.index.doc_len[doc_idx])
                if contribution == 0.0:
                    continue
                hit = hits.get(doc_idx)
                if hit is None:
                    hit = Hit(doc_id=self.index.doc_ids[doc_idx], score=0.0)
                    hits[doc_idx] = hit
                hit.score += contribution
                if explain:
                    hit.contributions[term] = round(contribution, 6)
        return {h.doc_id: h for h in hits.values()}

    def search(self, query: str, k: int = 10, explain: bool = False) -> list[Hit]:
        if k <= 0:
            raise ValueError("k must be >= 1")
        hits = list(self.score(query, explain=explain).values())
        hits.sort(key=lambda h: (-h.score, h.doc_id))
        return hits[:k]

    # ------------------------------------------------------------------- audit

    def explain(self, query: str, doc_id: str) -> dict:
        """Everything a reviewer needs to check one score by hand."""
        doc_idx = self.index.doc_index(doc_id)
        dl = self.index.doc_len[doc_idx]
        rows = []
        total = 0.0
        for term in self.query_terms(query):
            tf = self.index.tf(term, doc_idx)
            idf = self.idf(term)
            norm = self._norm(tf, dl)
            contribution = idf * norm
            total += contribution
            rows.append(
                {
                    "term": term,
                    "tf": tf,
                    "df": self.index.df(term),
                    "idf": round(idf, 6),
                    "length_norm": round(norm, 6),
                    "contribution": round(contribution, 6),
                }
            )
        rows.sort(key=lambda r: -r["contribution"])
        return {
            "doc_id": doc_id,
            "doc_len": dl,
            "avgdl": round(self.index.avgdl, 4),
            "k1": self.k1,
            "b": self.b,
            "score": round(total, 6),
            "terms": rows,
        }


def search(index: InvertedIndex, query: str, k: int = 10, explain: bool = False, **params) -> list[Hit]:
    return BM25(index, **params).search(query, k=k, explain=explain)


__all__ = ["BM25", "Hit", "search"]
