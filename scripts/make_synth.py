"""Build the synthetic set and print its statistics.

Usage:
    python scripts/make_synth.py
    python scripts/make_synth.py --per-type 100 --seed 20261205
    python scripts/make_synth.py --allow-duplicates   # old behaviour, for a diff

The output is gitignored. It is reproducible from `--seed` and the corpus, and
its sha256 is recorded in results/w2_report.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evidex import synth  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def dump_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus.sample.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "synth.jsonl"))
    ap.add_argument("--stats", default=str(ROOT / "results" / "synth_stats.json"))
    ap.add_argument("--dist", default=str(ROOT / "results" / "label_dist.json"))
    ap.add_argument("--per-type", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--allow-duplicates", action="store_true")
    args = ap.parse_args(argv)

    corpus = load_jsonl(Path(args.corpus))
    pairs, stats = synth.build_pairs(corpus, args.per_type, args.seed, args.allow_duplicates)
    out = Path(args.out)
    dump_jsonl(pairs, out)

    dist = synth.label_distribution(pairs)
    dup = synth.duplicate_rate(pairs)
    stats.update({
        "pairs": len(pairs),
        "label_distribution": dist,
        "duplicate_rate": round(dup, 4),
        "sha256": sha256_of(out),
        "seed": args.seed,
    })
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats).write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.dist).write_text(json.dumps(dist, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"pairs: {len(pairs)}")
    print(f"labels: {dist}")
    print(f"available_unique: {stats['available_unique']}")
    print(f"shortfall: {stats['shortfall']}  duplicates_kept: {stats['duplicates_kept']}")
    print(f"duplicate_rate: {dup:.4f}")
    print(f"sha256: {stats['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
