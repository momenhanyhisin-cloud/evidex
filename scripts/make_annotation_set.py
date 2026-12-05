"""Build the annotation set and a single-file annotator.

Products:

    annotation/pairs.jsonl           80 pairs, without labels
    annotation/labels_template.csv   the shape both passes must have
    annotation/annotate_passN.html   open it, press 1-4, it saves to localStorage

Sampling is stratified by label and deterministic for a seed. The annotator has
no model hint in it on purpose: W5 is a reliability check on the task definition,
and a suggestion on screen turns it into a test of obedience.

Usage:
    python scripts/make_annotation_set.py --n 80 --seed 7 --pass-no 1
"""

from __future__ import annotations

import argparse
import json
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
    import random

    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {lab: [] for lab in LABELS}
    for p in pairs:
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
<meta charset="utf-8">
<title>Evidex \u6a19\u6ce8 \u00b7 \u7b2c {pass_no} \u904d</title>
<style>
  body {{ font: 16px/1.6 -apple-system, "Noto Sans CJK SC", system-ui, sans-serif;
         max-width: 900px; margin: 32px auto; padding: 0 16px; color: #1b1b1b; }}
  h1 {{ font-size: 18px; font-weight: 600; }}
  .bar {{ position: sticky; top: 0; background: #fff; padding: 12px 0; border-bottom: 1px solid #e5e5e5; }}
  .card {{ border: 1px solid #e5e5e5; border-radius: 10px; padding: 18px; margin: 18px 0; }}
  .card.done {{ border-color: #111; background: #fafafa; }}
  .lab {{ font-size: 12px; color: #888; letter-spacing: .08em; }}
  .claim {{ font-weight: 600; margin: 8px 0 4px; }}
  .sent {{ margin: 0; }}
  .keys {{ display: flex; gap: 8px; margin-top: 14px; flex-wrap: wrap; }}
  button {{ font: inherit; padding: 8px 14px; border: 1px solid #ccc; background: #fff;
            border-radius: 8px; cursor: pointer; }}
  button.on {{ background: #111; color: #fff; border-color: #111; }}
  code {{ background: #f4f4f4; padding: 2px 5px; border-radius: 4px; }}
</style>
<h1>Evidex \u6a19\u6ce8 \u00b7 \u7b2c {pass_no} \u904d \u00b7 <span id="done">0</span>/<span id="total">0</span></h1>
<p>\u6309 <code>1</code> \u652f\u6491 \u00b7 <code>2</code> \u51b2\u7a81 \u00b7 <code>3</code> \u4e0d\u8db3 \u00b7 <code>4</code> \u65e0\u5173\u3002\u81ea\u52a8\u5b58\u76d8\uff0c\u5173\u6389\u518d\u5f00\u7ee7\u7eed\u3002\u6807\u5b8c\u70b9\u300c\u5bfc\u51fa CSV\u300d\uff0c\u5b58\u6210 <code>labels_pass{pass_no}.csv</code>\u3002</p>
<div class="bar"><button id="export">\u5bfc\u51fa CSV</button>
<button id="reset">\u6e05\u7a7a\u672c\u904d</button>
<span id="saved" style="color:#888;margin-left:12px"></span></div>
<div id="list"></div>
<script>
const PASS = "{pass_no}";
const PAIRS = {pairs};
const KEY = "evidex-labels-" + PASS;
let marks = JSON.parse(localStorage.getItem(KEY) || "{{}}");
const LAB = {{"1":"SUPPORT","2":"CONTRADICT","3":"INSUFFICIENT","4":"IRRELEVANT"}};
const list = document.getElementById("list");
const doneEl = document.getElementById("done");
document.getElementById("total").textContent = PAIRS.length;
function render() {{
  list.innerHTML = "";
  PAIRS.forEach((p, i) => {{
    const d = document.createElement("div");
    d.className = "card" + (marks[p.id] ? " done" : "");
    d.innerHTML = '<div class="lab">#' + (i + 1) + " \u00b7 " + p.id + "</div>" +
      '<p class="claim"></p><p class="sent"></p>';
    d.querySelector(".claim").textContent = "\u4e3b\u5f20\uff1a" + p.claim;
    d.querySelector(".sent").textContent = "\u5019\u9009\u53e5\uff1a" + p.sentence;
    const keys = document.createElement("div");
    keys.className = "keys";
    Object.entries(LAB).forEach(([k, name]) => {{
      const b = document.createElement("button");
      b.textContent = k + " " + name;
      if (marks[p.id] === name) b.className = "on";
      b.onclick = (e) => {{ e.stopPropagation(); set(p.id, name); }};
      keys.appendChild(b);
    }});
    d.appendChild(keys);
    list.appendChild(d);
  }});
  doneEl.textContent = Object.keys(marks).length;
}}
function set(id, name) {{
  if (marks[id] === name) delete marks[id]; else marks[id] = name;
  localStorage.setItem(KEY, JSON.stringify(marks));
  document.getElementById("saved").textContent = "\u5df2\u5b58 " + new Date().toLocaleTimeString();
  render();
}}
document.addEventListener("keydown", (e) => {{
  if (!LAB[e.key]) return;
  const left = PAIRS.filter(p => !marks[p.id]);
  if (!left.length) return;
  set(left[0].id, LAB[e.key]);
  window.scrollTo({{ top: 0, behavior: "smooth" }});
}});
document.getElementById("export").onclick = () => {{
  const rows = ["id,label"];
  PAIRS.forEach(p => rows.push(p.id + "," + (marks[p.id] || "")));
  const blob = new Blob([rows.join("\\n") + "\\n"], {{ type: "text/csv" }});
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
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default=str(ROOT / "data" / "synth.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "annotation"))
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pass-no", default="1")
    args = ap.parse_args(argv)

    pairs = load_jsonl(Path(args.synth))
    picked = stratified_sample(pairs, args.n, args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"a{i + 1:03d}", "claim": p["claim"], "sentence": p["sentence"]}
            for i, p in enumerate(picked)]
    (out_dir / "pairs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out_dir / "labels_template.csv").write_text(
        "id,label\n" + "".join(f"{r['id']},\n" for r in rows), encoding="utf-8")
    (out_dir / f"annotate_pass{args.pass_no}.html").write_text(
        HTML.replace("{pass_no}", str(args.pass_no)).replace("{pairs}", json.dumps(rows, ensure_ascii=False)),
        encoding="utf-8")

    counts: dict[str, int] = {}
    for p in picked:
        counts[p["label"]] = counts.get(p["label"], 0) + 1
    print(f"pairs {len(rows)}  (true labels, recorded for the audit trail only: {counts})")
    print(f"open {out_dir / f'annotate_pass{args.pass_no}.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
