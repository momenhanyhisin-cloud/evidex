# Stage 3 report — a model, and the number that refuses to be a result

Scope: W3 only. W1 (retrieval) and W2 (features, synthetic set) are in `REPORT.md`.
Everything here is reproducible with `python scripts/train_w3.py`.

---

## 1. What was run

A hand-written one-vs-rest logistic regression (numpy only, gradient checked
against a numerical gradient in `tests/test_model.py`) on the twelve features of
W2. 420 unique pairs, 18 documents, `lam=0.01`, seed 42.

Two protocols, because one of them lies:

| Protocol | Folds | What it answers |
| --- | --- | --- |
| `random` | stratified 5-fold over pairs | the standard setup |
| `grouped` | leave-one-document-out, 6 folds | can a claim be judged by a model that has never seen the document its evidence came from |

The grouped split leaks nothing: `leaked_groups` is 0 on every fold, asserted in
`tests/test_cv.py`.

## 2. Results

| Run | macro-F1 | accuracy |
| --- | --- | --- |
| random 5-fold, 12 features | 0.9955 | 0.9952 |
| leave-one-document-out, 12 features | 0.9959 | 0.9952 |
| leave-one-document-out, **without `bm25_norm`** | 0.8922 | 0.9238 |
| random 5-fold, without `bm25_norm` | 0.8942 | 0.9262 |
| majority-label baseline | 0.1379 | 0.6667 |

Per-generator accuracy under the grouped protocol: number 1.00, negation 1.00,
quantifier 1.00, paraphrase 1.00, irrelevant 1.00, background 0.98.

## 3. Three things this means

**The leakage hypothesis was wrong.** I expected grouped folds to fall. They did
not: 0.9959 against 0.9955, a difference of 0.0004. So the high score is not the
familiar "same sentence in train and test" disease. Saying so is less exciting
than reporting a dramatic drop, and it is what the numbers say.

**The real cause is that every class has a deterministic signature.** A
`number` pair differs from its evidence in exactly one numeral, so `num_conflict`
is 1 by construction; a `background` pair has `para_distance` 0.67 by
construction. The classifier is not judging evidence, it is inverting my own
generator. A model that can be inverted by reading the generator script is a
plumbing test, not a result.

**`bm25_norm` is worth 0.10 of the score, and it should not be.** Removing it
costs 0.8942 → 0.9955 on the random protocol. That is the constructive artefact
from W2, priced. It stays in the report as a number with a warning attached, not
as evidence that retrieval proximity works.

## 4. What this does not show

A claim written by a person, aimed at a document, is not a perturbed copy of a
sentence in it. Until such claims exist — which requires the annotations in W5 —
no figure in this file may be quoted as an accuracy of the task. What it does
show is that the pipeline runs end to end, the gradient is correct, the folds
are clean, and every number is one command away.

For contrast, the supplied W3 package reported macro-F1 0.922 on a 600-pair set
with 155 duplicated pairs and the same near-copy construction. Its number is not
wrong; it is a different measurement on an easier set, and it cannot be compared
to these rows.

## 5. Reproduce

```bash
python scripts/make_synth.py --per-type 100 --seed 20261205   # 420 pairs
python scripts/train_w3.py                                    # both protocols
python scripts/train_w3.py --drop bm25_norm --out results/w3_metrics_nobm25.json
python -m unittest discover -s tests                          # 164 tests
```

`results/w3_metrics.json` is regenerated, not committed, like `data/synth.jsonl`:
the seed and the script are the evidence.
