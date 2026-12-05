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
| W3 | Does the model beat a BM25 threshold, once folds are clean? | **done, 164 tests** |
| W4 | Do the probabilities mean what they say, and what is the cost at 5% FPR? | next, needs annotations |

The order is deliberate. A model trained on features nobody checked is a number
with a citation attached.

## The four labels

Given a claim *C* and a sentence *S* from the retrieved context:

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

`num_conflict` is **set-based, not positional**: `2020 2023` against `2023 2020`
is not a conflict. `para_distance` returns **1 (unknown)** when the context
carries no structure, because a missing value must not look like a finding.

## The synthetic set

420 unique pairs from six perturbation generators (number, negation, quantifier,
paraphrase, irrelevant, background), duplicate rate 0.000, 18 documents.
Regenerated, not committed:

```bash
python scripts/make_synth.py --per-type 100 --seed 20261205
```

Three rules were bought with a first version that violated them: no cross-language
substitution, no substring replacement without a boundary check, no silent padding
(the shortfall of 180 pairs is reported, not filled by copying).

## The model, and the number that refuses to be a result

Hand-written logistic regression, one-vs-rest, gradient checked numerically.

| Run | macro-F1 | accuracy |
| --- | --- | --- |
| random 5-fold, 12 features | 0.9955 | 0.9952 |
| leave-one-document-out, 12 features | 0.9959 | 0.9952 |
| leave-one-document-out, without `bm25_norm` | 0.8922 | 0.9238 |
| majority baseline | 0.1379 | 0.6667 |

I expected the grouped protocol to knock the score down. It did not (0.9959 vs
0.9955), so the leakage hypothesis is wrong. The ceiling comes from somewhere
else: every class has a deterministic feature signature because every claim is a
perturbation of its own evidence. The classifier is inverting my generator, not
judging evidence. `bm25_norm` alone is worth 0.10 of the score — the W2 artefact,
priced.

None of these numbers may be quoted as the accuracy of the task. They test the
plumbing. `results/w3_report.md` says so in full.

## Quick start

Standard library plus numpy, Python 3.10+.

```bash
python -m unittest discover -s tests          # 164 tests

python -m evidex.cli build data/sample.jsonl --out index.json
python -m evidex.cli query "AUC 検出器" --index index.json --k 3 --trace

python scripts/make_synth.py                  # 420 pairs, sha256 printed
python scripts/feature_signal.py              # per-label means and AUC
python scripts/train_w3.py                    # random vs leave-one-document-out
```

## Repository layout

```
evidex/
  text.py     normalization, tokenizers, numbers, negation, quantifiers, entities
  index.py    inverted index, positional postings, save/load
  bm25.py     BM25 over either tokenizer, with an explain() trace
  features.py the twelve features, one function each
  synth.py    six perturbation generators and the set builder
  model.py    logistic regression and OvR wrapper, numpy only
  cv.py       metrics, stratified and grouped folds, leakage counter
  audit.py    random-sample audit table, precision report
  cli.py      build / query / stats
scripts/
  make_synth.py      build data/synth.jsonl and its statistics
  feature_signal.py  per-label feature means and univariate AUC
  train_w3.py        both CV protocols, with an optional --drop ablation
results/
  w2_report.md   stage 2: six defects and the feature table
  w3_report.md   stage 3: both protocols and why the number is not a result
  synth_stats.json / label_dist.json / feature_signal.json
```

## Verification

W1's BM25 value (`0.902317`) is re-derived by hand in `tests/test_bm25.py` to nine
decimal places. The W3 gradient is checked against a numerical gradient. The
synthetic set's `sha256` is printed by its generator. 164 tests: `text` 14,
`index` 11, `bm25` 17, `persistence` 5, `features` 54, `synth` 37, `model` 11,
`cv` 15.

## Limits

- The corpus is 90 sentences across 18 documents. It is a fixture, not a
  benchmark.
- The synthetic set validates generators and features, not the task.
- `causal_diff` and `modal_diff` have zero variance on this fixture.
- No human annotations exist yet. Until they do, no precision number belongs in a
  paper, and the 5%-FPR thresholds stay undecided.

## License

MIT. See `LICENSE`.
