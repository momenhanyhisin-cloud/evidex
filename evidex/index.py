"""Inverted index over character bigrams (or any tokeniser).

The index is deliberately small and boring: postings, document lengths, and the
three numbers BM25 needs (N, avgdl, df). Everything is serialisable to JSON so a
result can be reproduced from a file, not only from a running process.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from .text import char_bigrams, get_tokenizer


class InvertedIndex:
    def __init__(self, tokenizer: str = "char_bigrams"):
        self.tokenizer_name = tokenizer
        self._tokenize = get_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
        if not isinstance(tokenizer, str):
            self.tokenizer_name = getattr(tokenizer, "__name__", "custom")
        self.doc_ids: list[str] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self._seen: set[str] = set()
        self._avgdl: float | None = None

    # ---------------------------------------------------------------- building

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self._seen:
            raise ValueError(f"duplicate doc_id: {doc_id!r}")
        tokens = self._tokenize(text)
        idx = len(self.doc_ids)
        self.doc_ids.append(doc_id)
        self.doc_len.append(len(tokens))
        self._seen.add(doc_id)
        counts: dict[str, int] = defaultdict(int)
        for tok in tokens:
            counts[tok] += 1
        for term, tf in counts.items():
            self.postings[term][idx] = tf
        self._avgdl = None  # invalidate cached average

    def add_many(self, items: Iterable[tuple[str, str]]) -> None:
        for doc_id, text in items:
            self.add(doc_id, text)

    def add_records(self, records: Sequence[dict], id_field: str = "id", text_field: str = "text") -> None:
        for record in records:
            self.add(str(record[id_field]), record[text_field])

    # ------------------------------------------------------------------ stats

    @property
    def n_docs(self) -> int:
        return len(self.doc_ids)

    @property
    def avgdl(self) -> float:
        if self._avgdl is None:
            self._avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        return self._avgdl

    def df(self, term: str) -> int:
        """Number of documents containing `term` (0 when unknown)."""
        return len(self.postings.get(term, ()))

    def tf(self, term: str, doc_idx: int) -> int:
        return self.postings.get(term, {}).get(doc_idx, 0)

    def doc_index(self, doc_id: str) -> int:
        try:
            return self.doc_ids.index(doc_id)
        except ValueError:
            raise KeyError(doc_id) from None

    @property
    def terms(self) -> int:
        return len(self.postings)

    # ------------------------------------------------------------ persistence

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "tokenizer": self.tokenizer_name,
            "doc_ids": self.doc_ids,
            "doc_len": self.doc_len,
            "postings": {t: {str(d): tf for d, tf in plist.items()} for t, plist in self.postings.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "InvertedIndex":
        if data.get("version") != 1:
            raise ValueError(f"unsupported index version: {data.get('version')!r}")
        obj = cls(data["tokenizer"])
        obj.doc_ids = [str(x) for x in data["doc_ids"]]
        obj.doc_len = [int(x) for x in data["doc_len"]]
        if len(obj.doc_ids) != len(obj.doc_len):
            raise ValueError("doc_ids and doc_len disagree in length")
        obj.postings = defaultdict(dict)
        for term, plist in data["postings"].items():
            for d, tf in plist.items():
                obj.postings[term][int(d)] = int(tf)
        obj._seen = set(obj.doc_ids)
        obj._avgdl = None
        return obj

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_index(docs: Sequence[tuple[str, str]], tokenizer: str = "char_bigrams") -> InvertedIndex:
    index = InvertedIndex(tokenizer=tokenizer)
    index.add_many(docs)
    return index


__all__ = ["InvertedIndex", "build_index", "char_bigrams"]
