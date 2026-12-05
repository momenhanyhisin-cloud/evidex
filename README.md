# Evidex

![ci](https://github.com/momenhanyhisin-cloud/evidex/actions/workflows/ci.yml/badge.svg)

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
| W5 | Is the four-way definition reproducible by a human? | tooling ready (420-pair and 240-pair sheets), **kappa not measured** |
| W6 | Does the model survive real text, and can a label be pointed at? | **done, 206 tests** — real-corpus prior negative, spans added |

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
python scripts/make_annotation_set.py --all --pass-no 1   # or --n 80 --seed 7
# open annotation/annotate_pass1.html, press 1-4, export labels_pass1.csv
# 24 hours later: --pass-no 2
python scripts/compute_kappa.py                            # no arguments
```

`compute_kappa.py` reads `annotation/labels_pass1.csv` and
`annotation/labels_pass2.csv`, writes `results/kappa.json` plus a
disagreement sheet, and exits 2 rather than invent a number. The annotator shows
the claim and the candidate sentence and nothing else, so agreement is not
contaminated by a hint or by the true label.

## Real corpus and evidence spans

A second corpus was assembled from arXiv abstracts and checked against the API:
105 papers, 105/105 titles matching the response, 708/708 sentences appearing
verbatim inside the corresponding abstract (`data/arxiv_sources.tsv`).
`scripts/fetch_arxiv_corpus.py` re-fetches and re-splits them, so the data can be
audited without trusting this repository; its splitter is not the one used for
the reference file (732 vs 708 sentences) and it prints the per-document
difference instead of hiding it. The corpus itself is not committed: it is
regenerated, which keeps the repository small and the provenance checkable.

The first measurement on real text is a negative result worth keeping. The best
candidate's `bm25_norm` averages 0.860 at rank 1 and 0.474 at rank 4, where the
synthetic set gave every SUPPORT and every CONTRADICT exactly 1.000. Exact term
overlap between a claim and its evidence is also rare: 1 of 1132 candidate pairs
reaches 80% span coverage, and 322 of 332 same-abstract neighbour pairs share no
matching content term at all. Lexical features do not transfer, which is why the
real set needs annotation before any accuracy is quoted.

`evidex/spans.py` makes a label inspectable rather than merely asserted. For a
claim and a sentence it returns the shortest window covering the most claim
terms, with character offsets valid against the original string, the terms it
matched, the terms it could not find, and the count of unmatched units inside the
window. `numeric_divergence` pairs numbers that appear on one side only, which is
what a reader needs in order to see why a pair was called CONTRADICT. Labels are
decided elsewhere; this module only says where to look. The label seams are
written out with quoted pairs in `docs/annotation-boundary.md`.

## Quick start

Standard library plus numpy, Python 3.10+.

```bash
python -m unittest discover -s tests          # 206 tests

python -m evidex.cli build data/sample.jsonl --out index.json
python -m evidex.cli query "AUC 検出器" --index index.json --k 3 --trace

python scripts/make_synth.py                  # 420 pairs, sha256 printed
python scripts/feature_signal.py              # per-label means and AUC
python scripts/train_w3.py                    # random vs leave-one-document-out
python scripts/train_w4.py                    # calibration, 5% FPR, baselines
python scripts/ablation.py                    # feature-group ablation

python scripts/fetch_arxiv_corpus.py          # rebuild the arXiv corpus (105 ids)
python scripts/build_real_pairs.py --limit 200 # real candidates + span coverage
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
  spans.py        evidence-span localisation, offsets into the original string
  agreement.py    Cohen's kappa
  audit.py        random-sample audit table, precision report
  cli.py          build / query / stats
scripts/
  make_synth.py / feature_signal.py / train_w3.py / train_w4.py / ablation.py
  make_annotation_set.py / compute_kappa.py
  fetch_arxiv_corpus.py  rebuild the 708-sentence arXiv corpus from the API
  build_real_pairs.py    real-corpus candidate pairs + retrieval statistics
docs/
  annotation-boundary.md  the five label seams, with quoted pairs
results/
  real_pairs_report.json  what retrieval looks like on real abstracts
  w2_report.md  six defects and the feature table
  w3_report.md  both CV protocols and why the number is not a result
  w4_report.md  calibration, baselines, ablation, the annotation gate
.github/workflows/
  ci.yml  tests, synth sha256, documented CLI ranking, annotation sheet, kappa exit code
```

## Verification

W1's BM25 value (`0.902317`) is re-derived by hand in `tests/test_bm25.py` to nine
decimal places. The W3 gradient is checked against a numerical gradient. ECE,
Brier, the FPR threshold and kappa each have a hand-computable test. Span
offsets are checked by slicing the original string.
206 tests: `text` 14, `index` 11, `bm25` 17, `persistence` 5, `features` 54,
`synth` 37, `model` 11, `cv` 15, `calibration` 10, `agreement` 8, `spans` 24.
CI runs those 206 tests on Python 3.10, 3.11 and 3.12, then checks that
`make_synth.py` still prints the documented sha256, that the CLI still returns
`ja03` at `9.7566` for `AUC 検出器`, and that `compute_kappa.py` still exits 2 when
no labels exist.

## Limits

- The corpus is 90 sentences across 18 documents. It is a fixture, not a
  benchmark.
- The synthetic set validates generators and features, not the task.
- No human annotations exist yet: no precision number belongs in a paper, and the
  thresholds stay provisional.
- On real abstracts, exact term overlap between a claim and its evidence is rare
  (1 of 1132 candidate pairs reaches 80% span coverage). Lexical features do not
  transfer; the 0.9959 is a property of the generator, not of the task.
- `causal_diff` and `modal_diff` still have zero variance; they are reported, not
  used.

## License

MIT. See `LICENSE`.
