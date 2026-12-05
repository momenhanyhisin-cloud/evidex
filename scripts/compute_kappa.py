"""Compute Cohen's kappa between the two annotation passes.

One command, no arguments:

    python scripts/compute_kappa.py

It looks for annotation/labels_pass1.csv and annotation/labels_pass2.csv, joins
them on id, and writes results/kappa.json plus results/disagreements.md. If
either file is missing it says so and exits 2 rather than inventing a number.

Explicit paths still work:

    python scripts/compute_kappa.py --pass1 a.csv --pass2 b.csv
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
    ap.add_argument("--dir", default=str(ROOT / "annotation"))
    ap.add_argument("--pass1", default=None)
    ap.add_argument("--pass2", default=None)
    ap.add_argument("--pairs", default=str(ROOT / "annotation" / "pairs.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "kappa.json"))
    ap.add_argument("--md", default=str(ROOT / "results" / "disagreements.md"))
    args = ap.parse_args(argv)

    base = Path(args.dir)
    p1_path = Path(args.pass1) if args.pass1 else base / "labels_pass1.csv"
    p2_path = Path(args.pass2) if args.pass2 else base / "labels_pass2.csv"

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
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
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

    for name, rows_by_id in (("pass1", a), ("pass2", b)):
        dist = {lab: sum(1 for v in rows_by_id.values() if v == lab) for lab in LABELS}
        print(f"{name}: {len(rows_by_id)} labels  {dist}")
    print(f"n {result['n']}  kappa {result['kappa']}  ({result['interpretation']})  disagreements {len(rows)}")
    if result["only_in_pass1"] or result["only_in_pass2"]:
        print(f"unmatched ids: pass1 {len(result['only_in_pass1'])}, pass2 {len(result['only_in_pass2'])}")
    print(f"-> {args.out}")
    print(f"-> {args.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
