"""Build the annotation set and a single-file annotator.

Products:

    annotation/pairs.jsonl           the pairs, without labels
    annotation/labels_template.csv   the shape both passes must have
    annotation/annotate_passN.html   open it, press 1-4, it saves to localStorage

Three modes:

    --all                 annotate every pair in the synthetic set (420)
    --n 80 --seed 7       stratified sample (the reliability-check subset)
    --from-jsonl FILE     annotate an arbitrary pair file, e.g. a real-corpus set

The annotator shows the claim and the candidate sentence and nothing else. No
model hint and no true label: a suggestion on screen would turn a reliability
check into a test of obedience.

Usage:
    python scripts/make_annotation_set.py --all --pass-no 1
    python scripts/make_annotation_set.py --n 80 --seed 7 --pass-no 2
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LABELS = ("SUPPORT", "CONTRADICT", "INSUFFICIENT", "IRRELEVANT")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder allocation of n seats across labels."""
    total = sum(counts.values())
    exact = {k: n * v / total for k, v in counts.items()}
    base = {k: int(v) for k, v in exact.items()}
    left = n - sum(base.values())
    for k in sorted(exact, key=lambda k: exact[k] - base[k], reverse=True)[:left]:
        base[k] += 1
    return base


def stratified_sample(pairs: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {lab: [] for lab in LABELS}
    for p in pairs:
        if p.get("label") in by_label:
            by_label[p["label"]].append(p)
    quotas = allocate({k: len(v) for k, v in by_label.items()}, n)

    picked: list[dict] = []
    for lab in LABELS:
        pool = list(by_label[lab])
        rng.shuffle(pool)
        picked.extend(pool[:quotas[lab]])
    rng.shuffle(picked)
    return picked


HTML = """<!doctype html>
<html lang="zh"><meta charset="utf-8">
<title>Evidex \u6a19\u6ce8 \u00b7 \u7b2c {pass_no} \u904d</title>
<style>
  :root {{ --ink:#1b1b1b; --line:#e3e3e3; }}
  body {{ font: 16px/1.65 -apple-system, "Noto Sans CJK SC", "Microsoft YaHei", system-ui, sans-serif;
         max-width: 880px; margin: 0 auto; padding: 24px 18px 96px; color: var(--ink); }}
  h1 {{ font-size: 18px; font-weight: 600; margin: 0 0 6px; }}
  .meta {{ color:#777; font-size:14px; }}
  .bar {{ position: sticky; top: 0; z-index: 9; background:#fff; border-bottom:1px solid var(--line);
         padding:10px 0; display:flex; gap:8px; flex-wrap:wrap; align-items:center; }}
  .card {{ border:1px solid var(--line); border-radius:10px; padding:16px 18px; margin:14px 0; }}
  .card.done {{ background:#fafafa; border-color:#bbb; }}
  .id {{ font-size:12px; color:#999; letter-spacing:.06em; }}
  .claim {{ font-weight:600; margin:8px 0 4px; }}
  .sent {{ margin:0; color:#333; }}
  .keys {{ display:flex; gap:8px; margin-top:12px; flex-wrap:wrap; }}
  button {{ font:inherit; padding:7px 13px; border:1px solid #ccc; background:#fff;
            border-radius:8px; cursor:pointer; }}
  button.on {{ background:#111; color:#fff; border-color:#111; }}
  code {{ background:#f3f3f3; padding:1px 5px; border-radius:4px; }}
  .hint {{ color:#777; font-size:13px; }}
</style>
<h1>Evidex \u6a19\u6ce8 \u00b7 \u7b2c {pass_no} \u904d</h1>
<div class="meta"><span id="done">0</span> / <span id="total">0</span> \u5df2\u6807 \u00b7
  \u5269\u4e0b <span id="left">0</span> \u6761\u3002\u81ea\u52a8\u5b58\u76d8\uff0c\u5173\u6389\u518d\u5f00\u7ee7\u7eed\u3002</div>
<div class="bar">
  <button id="export">\u5bfc\u51fa CSV</button>
  <button id="filter">\u53ea\u770b\u672a\u6807</button>
  <button id="reset">\u6e05\u7a7a\u672c\u904d</button>
  <span class="hint" id="saved"></span>
</div>
<p class="hint">\u6309 <code>1</code> \u652f\u6491 SUPPORT \u00b7 <code>2</code> \u51b2\u7a81 CONTRADICT \u00b7
<code>3</code> \u4e0d\u8db3 INSUFFICIENT \u00b7 <code>4</code> \u65e0\u5173 IRRELEVANT\u3002
\u5bfc\u51fa\u5b58\u4e3a <code>labels_pass{pass_no}.csv</code>\uff1b\u4e24\u904d\u6807\u5b8c\uff0c\u4e00\u6761\u547d\u4ee4\u7b97 \u03ba\u3002</p>
<div id="list"></div>
<script>
const PASS = "{pass_no}";
const PAIRS = {pairs};
const KEY = "evidex-labels-" + PASS;
const LAB = {{"1":"SUPPORT","2":"CONTRADICT","3":"INSUFFICIENT","4":"IRRELEVANT"}};
let marks = JSON.parse(localStorage.getItem(KEY) || "{{}}");
let onlyUnmarked = false;
const list = document.getElementById("list");

function counts() {{
  const c = {{SUPPORT:0, CONTRADICT:0, INSUFFICIENT:0, IRRELEVANT:0}};
  Object.values(marks).forEach(v => {{ if (c[v] !== undefined) c[v]++; }});
  return c;
}}
function render() {{
  list.innerHTML = "";
  const view = onlyUnmarked ? PAIRS.filter(p => !marks[p.id]) : PAIRS;
  view.forEach((p) => {{
    const d = document.createElement("div");
    d.className = "card" + (marks[p.id] ? " done" : "");
    const id = document.createElement("div"); id.className = "id"; id.textContent = p.id;
    const cl = document.createElement("p"); cl.className = "claim"; cl.textContent = "\u4e3b\u5f20\uff1a" + p.claim;
    const se = document.createElement("p"); se.className = "sent"; se.textContent = "\u5019\u9009\u53e5\uff1a" + p.sentence;
    const keys = document.createElement("div"); keys.className = "keys";
    Object.entries(LAB).forEach(([k, name]) => {{
      const b = document.createElement("button");
      b.textContent = k + " " + name;
      if (marks[p.id] === name) b.className = "on";
      b.onclick = () => set(p.id, name);
      keys.appendChild(b);
    }});
    d.append(id, cl, se, keys);
    list.appendChild(d);
  }});
  const c = counts();
  document.getElementById("done").textContent = Object.keys(marks).length;
  document.getElementById("total").textContent = PAIRS.length;
  document.getElementById("left").textContent = PAIRS.length - Object.keys(marks).length;
  document.getElementById("saved").textContent =
    "S" + c.SUPPORT + " / C" + c.CONTRADICT + " / I" + c.INSUFFICIENT + " / R" + c.IRRELEVANT;
}}
function set(id, name) {{
  if (marks[id] === name) delete marks[id]; else marks[id] = name;
  localStorage.setItem(KEY, JSON.stringify(marks));
  render();
  if (!onlyUnmarked) return;
  const card = list.children[0];
  if (card) window.scrollTo({{ top: card.offsetTop - 70, behavior: "smooth" }});
}}
document.addEventListener("keydown", (e) => {{
  if (!LAB[e.key] || e.metaKey || e.ctrlKey) return;
  const left = PAIRS.filter(p => !marks[p.id]);
  if (!left.length) return;
  set(left[0].id, LAB[e.key]);
}});
document.getElementById("filter").onclick = (e) => {{
  onlyUnmarked = !onlyUnmarked;
  e.target.textContent = onlyUnmarked ? "\u663e\u793a\u5168\u90e8" : "\u53ea\u770b\u672a\u6807";
  render();
}};
document.getElementById("export").onclick = () => {{
  const rows = ["id,label"];
  PAIRS.forEach(p => rows.push(p.id + "," + (marks[p.id] || "")));
  const blob = new Blob([rows.join("\\n") + "\\n"], {{ type: "text/csv;charset=utf-8" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "labels_pass" + PASS + ".csv";
  a.click();
}};
document.getElementById("reset").onclick = () => {{
  if (confirm("\u6e05\u7a7a\u672c\u904d\u6240\u6709\u6807\u8bb0\uff1f")) {{ marks = {{}}; localStorage.removeItem(KEY); render(); }}
}};
render();
</script>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default=str(ROOT / "data" / "synth.jsonl"))
    ap.add_argument("--from-jsonl", default=None, help="annotate an existing pair file as-is")
    ap.add_argument("--out-dir", default=str(ROOT / "annotation"))
    ap.add_argument("--all", action="store_true", help="use every pair instead of a sample")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pass-no", default="1")
    args = ap.parse_args(argv)

    if args.from_jsonl:
        source = load_jsonl(Path(args.from_jsonl))
        pairs = [{"claim": r["claim"], "sentence": r["sentence"], "label": r.get("label", "?")}
                 for r in source]
    else:
        pairs = load_jsonl(Path(args.synth))
        if not args.all:
            pairs = stratified_sample(pairs, args.n, args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"a{i + 1:03d}", "claim": p["claim"], "sentence": p["sentence"]}
            for i, p in enumerate(pairs)]
    (out_dir / "pairs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out_dir / "labels_template.csv").write_text(
        "id,label\n" + "".join(f"{r['id']},\n" for r in rows), encoding="utf-8")
    page = out_dir / f"annotate_pass{args.pass_no}.html"
    page.write_text(
        HTML.replace("{pass_no}", str(args.pass_no)).replace("{pairs}", json.dumps(rows, ensure_ascii=False)),
        encoding="utf-8")

    counts: dict[str, int] = {}
    for p in pairs:
        counts[p["label"]] = counts.get(p["label"], 0) + 1
    print(f"pairs {len(rows)}  (labels, for the audit trail only: {counts})")
    print(f"open {page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
