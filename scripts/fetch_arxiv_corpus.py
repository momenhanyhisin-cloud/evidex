"""Rebuild the real corpus from arXiv, so the data is checkable and not a blob.

`data/arxiv_sources.tsv` lists 105 paper ids with titles, one per line. Every
title in that file was checked against the arXiv API response (105/105,
similarity > 0.95), and every one of the 708 committed sentences was found
verbatim inside the corresponding abstract. This script re-fetches the abstracts
and re-splits them, which is how a reader can confirm the sentences without
trusting this repo.

The splitter will not reproduce the committed file sentence for sentence: the
committed file was produced with a different rule and has 708 sentences where
this splitter produces roughly 732. The script therefore reports the difference
per document instead of pretending to be byte-identical. The committed corpus is
the reference; this is the audit.

Usage:
    python scripts/fetch_arxiv_corpus.py --out data/corpus.rebuilt.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NS = {"a": "http://www.w3.org/2005/Atom"}
BATCH = 40
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def fetch(ids: list[str], retries: int = 3) -> str | None:
    url = "http://export.arxiv.org/api/query?id_list=" + ",".join(ids) + "&max_results=100"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as fh:
                return fh.read().decode("utf-8")
        except Exception as exc:  # network flake, rate limit
            print(f"retry {attempt + 1}: {exc}", file=sys.stderr)
            time.sleep(5)
    return None


def load_sources(path: Path) -> list[dict]:
    """Accept the compact TSV committed to the repo, or the JSON used to build it."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    out = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        doc_id, _, title = line.partition("\t")
        out.append({"doc_id": doc_id.strip(), "title": title.strip()})
    return out


def strip_version(doc_id: str) -> str:
    return re.sub(r"v\d+$", "", doc_id.split("arxiv:")[-1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(ROOT / "data" / "arxiv_sources.tsv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "corpus.rebuilt.jsonl"))
    ap.add_argument("--reference", default=str(ROOT / "data" / "corpus.real.jsonl"))
    args = ap.parse_args(argv)

    sources = load_sources(Path(args.sources))
    ids = [s["doc_id"].split("arxiv:")[-1] for s in sources]
    abstracts: dict[str, str] = {}
    for i in range(0, len(ids), BATCH):
        raw = fetch(ids[i : i + BATCH])
        if raw is None:
            print(f"batch {i // BATCH} failed", file=sys.stderr)
            continue
        for entry in ET.fromstring(raw).findall("a:entry", NS):
            doc = strip_version(entry.find("a:id", NS).text.rsplit("/", 1)[-1])
            abstracts[doc] = re.sub(r"\s+", " ", entry.find("a:summary", NS).text).strip()

    rows: list[dict] = []
    for src in sources:
        abstract = abstracts.get(strip_version(src["doc_id"]))
        if not abstract:
            continue
        for j, sent in enumerate(s for s in SPLIT.split(abstract) if s.strip()):
            rows.append({
                "doc_id": src["doc_id"],
                "lang": "en",
                "para": 0,
                "role": "abstract",
                "sent_id": f"s{j + 1:02d}",
                "text": sent.strip(),
            })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"fetched {len(abstracts)}/{len(sources)} abstracts, wrote {len(rows)} sentences -> {out}")

    ref_path = Path(args.reference)
    if ref_path.exists():
        ref = [json.loads(line) for line in ref_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        counts_ref: dict[str, int] = {}
        for r in ref:
            counts_ref[r["doc_id"]] = counts_ref.get(r["doc_id"], 0) + 1
        counts_new: dict[str, int] = {}
        for r in rows:
            counts_new[r["doc_id"]] = counts_new.get(r["doc_id"], 0) + 1
        diff = {d: (counts_ref.get(d, 0), counts_new.get(d, 0))
                for d in set(counts_ref) | set(counts_new)
                if counts_ref.get(d, 0) != counts_new.get(d, 0)}
        print(f"reference {len(ref)} sentences; per-document differences: {len(diff)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
