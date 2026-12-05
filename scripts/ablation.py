"""W6: feature-group ablation under the grouped protocol.

Dropping a group and re-running leave-one-document-out answers a different
question from a univariate AUC: not "does this feature carry signal" but "does
the model still work without it". On a set where every class has a deterministic
signature, a group that looks useless alone can still be the one the model leans
on.

Usage:
    python scripts/ablation.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from evidex import cv, features as F  # noqa: E402
from train_w3 import LABEL_TO_INT, design_matrix, group_keys, load_jsonl, run_protocol  # noqa: E402

GROUPS = {
    "full": [],
    "drop_numeric": ["num_match", "num_conflict", "time_conflict"],
    "drop_negation": ["neg_diff"],
    "drop_quant_modal": ["quant_diff", "modal_diff", "causal_diff"],
    "drop_entity": ["entity_overlap", "entity_conflict"],
    "drop_position": ["para_distance", "len_norm"],
    "drop_bm25": ["bm25_norm"],
    "numeric_only": ["neg_diff", "quant_diff", "entity_overlap", "entity_conflict",
                     "causal_diff", "modal_diff", "para_distance", "len_norm", "bm25_norm"],
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus.sample.jsonl"))
    ap.add_argument("--synth", default=str(ROOT / "data" / "synth.jsonl"))
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "results" / "ablation.json"))
    args = ap.parse_args(argv)

    corpus = load_jsonl(Path(args.corpus))
    pairs = load_jsonl(Path(args.synth))
    X_all = design_matrix(pairs, corpus)
    y = np.array([LABEL_TO_INT[p["label"]] for p in pairs])
    groups = group_keys(pairs, corpus)
    k = len(set(groups))

    full_f1 = None
    results = []
    for name, dropped in GROUPS.items():
        keep = [i for i, n in enumerate(F.FEATURE_NAMES) if n not in dropped]
        run = run_protocol(X_all[:, keep], y, list(cv.grouped_kfold(y, groups, k, args.seed)), args.lam)
        f1 = run["overall"]["macro_f1"]
        if name == "full":
            full_f1 = f1
        results.append({"group": name, "dropped": dropped, "n_features": len(keep),
                        "macro_f1": f1, "accuracy": run["overall"]["accuracy"]})

    for r in results:
        r["delta_vs_full"] = round(r["macro_f1"] - full_f1, 6)

    out = {"n_pairs": len(pairs), "n_docs": k, "lam": args.lam, "seed": args.seed, "results": results}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"{'group':<18}{'n_feat':>7}{'macro_f1':>11}{'delta':>10}")
    for r in sorted(results, key=lambda r: -r["macro_f1"]):
        print(f"{r['group']:<18}{r['n_features']:>7}{r['macro_f1']:>11}{r['delta_vs_full']:>10}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
