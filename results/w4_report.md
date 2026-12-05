# Stage 4–6 report — calibration, baselines, ablation, and the annotation gate

Scope: W4 (calibration + baselines), W5 (annotation tooling, kappa pending),
W6 (feature-group ablation). W1–W3 are in `REPORT.md`.

Everything below is one command away:

```bash
python scripts/train_w4.py     # calibration, 5% FPR, baselines
python scripts/ablation.py     # feature-group ablation
```

---

## 1. W4 — does the probability mean anything

Platt scaling per one-vs-rest class, fitted on inner out-of-fold logits inside
each outer training split. The outer protocol is leave-one-document-out, as in W3.

| Model | macro-F1 | accuracy | ECE | Brier | precision @ 5% FPR |
| --- | --- | --- | --- | --- | --- |
| calibrated | 0.9955 | 0.9952 | **0.0926** | **0.0370** | 0.8599 |
| uncalibrated | 0.9959 | 0.9952 | 0.1367 | 0.0558 | 0.8543 |

Delta ECE −0.0441, delta Brier −0.0188. Bootstrap CI on the calibrated macro-F1:
[0.9881, 1.0000].

Calibration improves what it is supposed to improve — the probabilities — and
costs 0.0004 macro-F1 in exchange. The point of "5% FPR" is that the number is
now honest about its own false positives, which the uncalibrated scores are not.

A defect found while testing this: the original `threshold_at_fpr` took
`np.quantile(negatives, 1 - fpr)` and then used `scores >= threshold`. Ties and
interpolation let the achieved FPR land above the requested one — 0.053 at
fpr = 0.05 on 200 rows, measured. It now counts the allowed false positives
instead, so the bound is exact; `tests/test_calibration.py` pins both cases.

## 2. W4 — the baselines, on the binary slice

The task is four-way, so the baselines are compared on the only question a BM25
score can answer: is this sentence SUPPORT, or not?

| System | precision | recall | F1 |
| --- | --- | --- | --- |
| calibrated LR | 1.0000 | 1.0000 | 1.0000 |
| B3 uncalibrated LR (in-sample threshold) | 1.0000 | 1.0000 | 1.0000 |
| B1 BM25 (any lexical match) | 0.2727 | 1.0000 | 0.4286 |
| B2 rules (no conflict flag) | 0.2597 | 1.0000 | 0.4124 |

Paired bootstrap against B1: +0.5725, CI [0.5016, 0.6462], p < 0.001.
Against B2: +0.5887, CI [0.5186, 0.6596], p < 0.001.
Against B3: +0.0000, CI [0, 0], p = 1.0.

**The last row is the honest one.** Calibration buys nothing on F1 here, and
saying otherwise would be a lie. B1 and B2 look terrible for a reason that is not
their fault: `bm25_norm` is 1.0 for both SUPPORT and CONTRADICT in this set, so
any lexical threshold flags 220 of 420 rows. That is the W2 artefact again,
showing up as a baseline that cannot win.

## 3. W6 — which features the model actually leans on

Leave-one-document-out macro-F1 when a group is removed:

| Removed | features left | macro-F1 | delta |
| --- | --- | --- | --- |
| nothing | 12 | 0.9959 | — |
| entity | 10 | 0.9926 | −0.0033 |
| quantifier + modal + causal | 9 | 0.9534 | −0.0426 |
| bm25_norm | 11 | 0.8942 | −0.1017 |
| negation | 11 | 0.8625 | −0.1334 |
| numeric (num_match, num_conflict, time_conflict) | 9 | 0.7733 | −0.2226 |
| position (para_distance, len_norm) | 10 | 0.7456 | −0.2503 |
| numeric only (3 features) | 3 | 0.4597 | −0.5362 |

Two readings, both worth keeping:

- **Numeric conflict is the load-bearing feature.** Removing the three numeric
  features costs 0.22; keeping only them still gives 0.46. That matches the W2
  univariate result (`time_conflict` 0.813, `num_conflict` 0.781) and is the one
  finding likely to survive a harder dataset, because numbers are what a
  contradiction check can actually verify.
- **Position features matter more than they look.** Dropping `para_distance` and
  `len_norm` costs 0.25, because in a synthetic set the distance between a claim
  and its evidence is itself a label. On real documents this should drop, and
  measuring that drop is what a real corpus is for.

## 4. W5 — the annotation gate (not yet measured)

The tooling runs:

```bash
python scripts/make_annotation_set.py --n 80 --seed 7 --pass-no 1
python scripts/make_annotation_set.py --n 80 --seed 7 --pass-no 2
# open annotation/annotate_pass1.html, press 1-4, export labels_pass1.csv
python scripts/compute_kappa.py --pass1 labels_pass1.csv --pass2 labels_pass2.csv
```

80 pairs, stratified by label (CONTRADICT 31, SUPPORT 11, INSUFFICIENT 19,
IRRELEVANT 19), deterministic for the seed. The annotator shows the claim and the
candidate sentence and nothing else — no model hint, no true label — because a
suggestion on screen turns a reliability check into a test of obedience.

`results/kappa.json` does not exist yet, and that is the correct state. The script
exits 2 rather than inventing a number. Two passes, at least 24 hours apart, are
the price of the one number that would let W4's thresholds be quoted.

Reading rule agreed in advance: kappa >= 0.60 means the four-way definition is
stable enough to build on; below that, the definition changes before the model
does.
