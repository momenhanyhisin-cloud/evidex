"""Compute Cohen's kappa between the two annotation passes.

Usage:
    python scripts/compute_kappa.py --pass1 labels_pass1.csv --pass2 labels_pass2.csv

Writes results/kappa.json and results/disagreements.md. If either file is
missing it says so and exits 2 rather than inventing a number.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evidex.agreement import cohen_kappa, disagreements, interpretation  # noqa: E402

LABELS = ["SUPPORT", "CONTRADICT", "INSUFFICIENT", "IRRELEVANT"]


def read_pass(path: Path) -> dict[str, str]:
    rows = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rid = (row.get("id") or "").strip()
            lab = (row.get("label") or "").strip().upper()
            if rid and lab in LABELS:
                rows[rid] = lab
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass1", required=True)
    ap.add_argument("--pass2", required=True)
    ap.add_argument("--pairs", default=str(ROOT / "annotation" / "pairs.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "kappa.json"))
    ap.add_argument("--md", default=str(ROOT / "results" / "disagreements.md"))
    args = ap.parse_args(argv)

    p1_path, p2_path = Path(args.pass1), Path(args.pass2)
    missing = [str(p) for p in (p1_path, p2_path) if not p.exists()]
    if missing:
        print("missing: " + ", ".join(missing))
        print("label both passes first; do not report a kappa you did not measure.")
        return 2

    a, b = read_pass(p1_path), read_pass(p2_path)
    ids = sorted(set(a) & set(b))
    if not ids:
        print("the two passes share no ids")
        return 2
    y1, y2 = [a[i] for i in ids], [b[i] for i in ids]

    result = cohen_kappa(y1, y2, LABELS)
    result["interpretation"] = interpretation(result["kappa"])
    result["only_in_pass1"] = sorted(set(a) - set(b))
    result["only_in_pass2"] = sorted(set(b) - set(a))
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    by_id = {}
    pairs_path = Path(args.pairs)
    if pairs_path.exists():
        for line in pairs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                by_id[row["id"]] = row

    rows = disagreements(y1, y2, ids)
    lines = [f"# Disagreements \u2014 kappa {result['kappa']} ({result['interpretation']})", "",
             f"n = {result['n']}, po = {result['po']}, pe = {result['pe']}", ""]
    for r in rows:
        pair = by_id.get(r["id"], {})
        lines += [f"## {r['id']}: pass1 {r['pass1']} / pass2 {r['pass2']}", "",
                  f"- claim: {pair.get('claim', '(not found)')}",
                  f"- sentence: {pair.get('sentence', '(not found)')}", ""]
    Path(args.md).write_text("\n".join(lines), encoding="utf-8")

    print(f"n {result['n']}  kappa {result['kappa']}  ({result['interpretation']})  disagreements {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
