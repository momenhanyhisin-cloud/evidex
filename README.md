# Evidex

**A claim–evidence tracer for Japanese and Chinese policy documents.**

Evidex takes one claim and a set of retrieved sentences, and says which sentence
actually carries the claim: `SUPPORT`, `CONTRADICT`, `INSUFFICIENT` or
`IRRELEVANT`. Retrieval gives you plausible sentences. Evidex asks the next
question — *is this sentence evidence for this claim, or just text about the same
topic?*

Most systems collapse the four cases into one relevance score. That is where
reports break: a sentence that says the opposite is highly relevant and is not
support. Evidex keeps them apart, with twelve features a person can read and
audit.

## Where it sits

| Stage | Question | Status |
| --- | --- | --- |
| W1 | Can I retrieve, and prove the arithmetic by hand? | **done, 47 tests** |
| W2 | Does each feature separate the four labels? | **done, 138 tests** |
| W3 | Does the model separate them once folds are clean? | **done, 164 tests** |
| W4 | Do the probabilities mean what they say, at 5% FPR? | **done, 182 tests** |
| W5 | Is the four-way definition reproducible by a human? | tooling ready, **kappa not measured** |

## The four labels

- **SUPPORT** — *S* asserts *C*. Numbers and named entities survive unchanged.
- **CONTRADICT** — *S* asserts something incompatible: a different number, the
  opposite polarity, a wider quantifier, a different year.
- **INSUFFICIENT** — *S* is on topic but carries no finding: background,
  definitions, method.
- **IRRELEVANT** — *S* is not about *C* at all.

## The twelve features

Each is a pure function of the claim, the sentence, and an explicit context dict.
No feature reads `label` or `generator`: `tests/test_features.py` passes both
through `ctx` and asserts not one value moves.

| Feature | Range | What it measures |
| --- | --- | --- |
| `num_match` | 0–1 | Jaccard overlap of the two number sets |
| `num_conflict` | 0–1 | both sides carry numbers and the value sets are disjoint |
| `neg_diff` | −1, 0, 1 | which side is negated |
| `quant_diff` | −2…2 | quantifier level, claim minus sentence |
| `entity_overlap` | 0–1 | share of claim entities present |
| `entity_conflict` | 0/1 | claim names an entity the sentence lacks |
| `causal_diff` | −2…2 | causal-connective level difference |
| `modal_diff` | −2…2 | modality level difference |
| `para_distance` | 0/1/2 | same paragraph / same document / different document |
| `len_norm` | ≥0 | sentence length ÷ corpus average |
| `bm25_norm` | 0–1 | claim→sentence BM25 ÷ best score for that claim |
| `time_conflict` | 0/1 | exclusive years, or future vs past on one event |

`num_conflict` is **set-based, not positional**. `para_distance` returns **1
(unknown)** when the context carries no structure, because a missing value must
not look like a finding.

## The synthetic set

420 unique pairs from six perturbation generators, duplicate rate 0.000, 18
documents. Regenerated, not committed:

```bash
python scripts/make_synth.py --per-type 100 --seed 20261205
```

Three rules were bought with a first version that violated them: no cross-language
substitution, no substring replacement without a boundary check, no silent padding
(the shortfall of 180 pairs is reported, not filled by copying).

## Model, calibration, ablations

Hand-written logistic regression, one-vs-rest, gradient checked numerically.

| Run | macro-F1 | ECE | Brier |
| --- | --- | --- | --- |
| random 5-fold | 0.9959 | — | — |
| leave-one-document-out (18 folds) | 0.9959 | — | — |
| leave-one-document-out, Platt-calibrated | 0.9955 | **0.0926** | **0.0370** |
| same, uncalibrated | 0.9959 | 0.1367 | 0.0558 |
| leave-one-document-out, without `bm25_norm` | 0.8942 | — | — |
| numeric features only | 0.4597 | — | — |
| majority baseline | 0.1379 | — | — |

The grouped protocol did not fail where I expected it to: 0.9959 against
0.9959, so "same sentence in train and test" is not the explanation. The ceiling
comes from construction — every class has a deterministic feature signature — and
`bm25_norm` alone is worth 0.10 of it. Calibration buys ECE and Brier and costs
0.0004 F1; it buys nothing on F1 against the uncalibrated model, and the report
says so instead of smiling.

**None of these numbers may be quoted as the accuracy of the task.** They test the
plumbing. `results/w3_report.md` and `results/w4_report.md` say so in full.

## The annotation gate

The one number missing is human inter-annotator agreement:

```bash
python scripts/make_annotation_set.py --n 80 --seed 7 --pass-no 1
# open annotation/annotate_pass1.html, press 1-4, export labels_pass1.csv
# 24 hours later: --pass-no 2
python scripts/compute_kappa.py --pass1 labels_pass1.csv --pass2 labels_pass2.csv
```

`results/kappa.json` does not exist yet. The script exits 2 rather than invent a
number. Reading rule agreed in advance: kappa >= 0.60 means the definition is
stable enough to build on; below that, the definition changes before the model
does.

## Quick start

Standard library plus numpy, Python 3.10+.

```bash
python -m unittest discover -s tests          # 182 tests

python -m evidex.cli build data/sample.jsonl --out index.json
python -m evidex.cli query "AUC 検出器" --index index.json --k 3 --trace

python scripts/make_synth.py                  # 420 pairs, sha256 printed
python scripts/feature_signal.py              # per-label means and AUC
python scripts/train_w3.py                    # random vs leave-one-document-out
python scripts/train_w4.py                    # calibration, 5% FPR, baselines
python scripts/ablation.py                    # feature-group ablation
```

## Repository layout

```
evidex/
  text.py         normalization, tokenizers, numbers, negation, quantifiers, entities
  index.py        inverted index, positional postings, save/load
  bm25.py         BM25 over either tokenizer, with an explain() trace
  features.py     the twelve features, one function each
  synth.py        six perturbation generators and the set builder
  model.py        logistic regression and OvR wrapper, numpy only
  cv.py           metrics, stratified and grouped folds, leakage counter
  calibration.py  Platt scaling, ECE, Brier, precision at a fixed FPR
  baselines.py    BM25 threshold, rules, uncalibrated model on the binary slice
  agreement.py    Cohen's kappa
  audit.py        random-sample audit table, precision report
  cli.py          build / query / stats
scripts/
  make_synth.py / feature_signal.py / train_w3.py / train_w4.py / ablation.py
  make_annotation_set.py / compute_kappa.py
results/
  w2_report.md  six defects and the feature table
  w3_report.md  both CV protocols and why the number is not a result
  w4_report.md  calibration, baselines, ablation, the annotation gate
```

## Verification

W1's BM25 value (`0.902317`) is re-derived by hand in `tests/test_bm25.py` to nine
decimal places. The W3 gradient is checked against a numerical gradient. ECE,
Brier, the FPR threshold and kappa each have a hand-computable test. 182 tests:
`text` 14, `index` 11, `bm25` 17, `persistence` 5, `features` 54, `synth` 37,
`model` 11, `cv` 15, `calibration` 10, `agreement` 8.

## Limits

- The corpus is 90 sentences across 18 documents. It is a fixture, not a
  benchmark.
- The synthetic set validates generators and features, not the task.
- `causal_diff` and `modal_diff` have zero variance on this fixture.
- No human annotations exist yet: no precision number belongs in a paper, and the
  thresholds stay provisional.

## License

MIT. See `LICENSE`.
