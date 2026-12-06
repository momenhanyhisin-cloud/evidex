# Lexical Features Do Not Transfer: A Negative Result in Claim–Evidence Verification

**Jin Xi** · Zhengzhou University · code: `evidex` · draft for LREC-COLING / ReScience C / an evaluation workshop

> Status: negative-result report. No accuracy on the real task is quoted, because no human
> annotations exist yet. Every synthetic number below is a property of the generator, not
> of the task, and is labelled as such.

## Abstract

Claim–evidence verification is usually reduced to a relevance score, but relevance and
support are different: a sentence that contradicts a claim is highly relevant and is not
support. We build `evidex`, a tracer that separates SUPPORT / CONTRADICT / INSUFFICIENT /
IRRELEVANT using twelve human-auditable lexical and structural features, a tokeniser-free
character BM25 with a per-term trace, and a hand-written one-vs-rest logistic regression
with Platt calibration. On a controlled synthetic set the pipeline reaches macro-F1 0.9959
under leave-one-document-out cross-validation (ECE 0.0926 after calibration). We then test
it on real text: 105 arXiv abstracts (708 sentences re-verified verbatim against the API).
The lexical signal does not transfer. The best candidate's normalised BM25 averages 0.860
at rank 1 (0.474 at rank 4) where the synthetic set gave every SUPPORT and CONTRADICT exactly
1.000; only 1 of 1132 real candidate pairs reaches 80% evidence-span coverage, and 322 of 332
same-abstract neighbour pairs share no matching content term. We report this negative result
rather than tune it away, keep the synthetic ceiling explicitly labelled as plumbing, and
gate any real-task accuracy behind a human inter-annotator agreement step that currently
exits with an error instead of inventing a kappa. We argue negative transfer results of this
kind are under-reported and are essential evidence about what lexical verification can and
cannot do.

## 1 Introduction

Fact-verification benchmarks such as FEVER establish that retrieving plausible sentences is
not the same as verifying a claim [@thorne2018]. Retrieval returns text *about* a topic;
verification must decide whether a sentence *carries* the claim. Collapsing the two into one
relevance score is where audit reports break, because contradiction is maximally relevant
and maximally non-supporting.

A natural first approach is lexical: number/entity overlap, negation and quantifier
differences, and BM25 similarity [@robertson2009]. Such features are cheap, interpretable and
auditable. The open question is whether they survive contact with real prose, where evidence
paraphrases rather than repeats the claim. We answer it negatively, and report the failure
with the same rigour as a positive result.

## 2 Method

**Labels.** SUPPORT (sentence asserts the claim; numbers/entities unchanged); CONTRADICT
(incompatible number, polarity, quantifier or year); INSUFFICIENT (on topic, no finding);
IRRELEVANT (not about the claim).

**Features.** Twelve pure functions of (claim, sentence, context): num_match, num_conflict
(set-based), neg_diff, quant_diff, entity_overlap, entity_conflict, causal_diff, modal_diff,
para_distance, len_norm, bm25_norm, time_conflict. No feature reads the label or generator;
a test passes both through context and asserts no value moves. Missing structure yields
para_distance = 1 (unknown), never a fabricated finding.

**Retrieval and model.** Character-level BM25 with an explain() trace; hand-written logistic
regression, one-vs-rest, gradient checked against a numerical gradient. Platt scaling
[@niculescu2005] evaluated by ECE and Brier at a fixed 5% false-positive rate.

**Protocols.** Random 5-fold and leave-one-document-out (18 folds) to detect sentence leakage;
feature-group ablations; a majority baseline.

**Annotation gate.** Human agreement is required before any real-task accuracy is quoted.
compute_kappa.py reads two blind annotation passes and exits 2 when labels are absent rather
than emitting a number.

## 3 Synthetic results are plumbing, not task accuracy

| Run | macro-F1 | ECE | Brier |
|---|---|---|---|
| random 5-fold | 0.9959 | — | — |
| leave-one-document-out | 0.9959 | — | — |
| LODO + Platt | 0.9955 | 0.0926 | 0.0370 |
| LODO uncalibrated | 0.9959 | 0.1367 | 0.0558 |
| LODO without bm25_norm | 0.8942 | — | — |
| numeric features only | 0.4597 | — | — |
| majority baseline | 0.1379 | — | — |

The grouped protocol did not drop (0.9959 vs 0.9959), so train/test sentence overlap is not
the explanation. The ceiling comes from construction: each class has a deterministic feature
signature. bm25_norm alone contributes ~0.10 F1. Calibration improves ECE/Brier and costs
0.0004 F1; it buys nothing on F1, and we say so. The synthetic set (420 pairs, six generators,
duplicate rate 0.000, 18 documents) validates generators and features, not the task.

## 4 The negative result on real text

We assembled 105 arXiv abstracts and checked them against the API: 105/105 titles match and
708/708 sentences appear verbatim in the corresponding abstract. A re-fetch script re-splits
with its own splitter (732 vs 708 sentences) and prints the per-document difference instead
of hiding it.

On this corpus the lexical signal collapses:
- best-candidate bm25_norm averages **0.860 at rank 1** and **0.474 at rank 4**, versus exactly
  **1.000** for every synthetic SUPPORT and CONTRADICT;
- only **1 of 1132** real candidate pairs reaches 80% evidence-span coverage;
- **322 of 332** same-abstract neighbour pairs share no matching content term at all.

Real evidence paraphrases: it restates a finding with different terms, so exact overlap — the
backbone of the synthetic signature — is rare. Lexical features therefore do not transfer,
and no real-task accuracy is quoted before human annotation.

## 5 Making labels inspectable

spans.py returns, for a claim and sentence, the shortest window covering the most claim terms,
with character offsets valid against the original string, the matched and unmatched terms,
and numeric_divergence pairing numbers present on only one side. A reader can see *where* to
look and *why* a pair was called CONTRADICT, rather than trusting an asserted label.

## 6 Discussion

The failure is informative, not merely disappointing. It bounds what lexical verification can
do: it works when evidence repeats the claim's terms (controlled or templated text) and fails
when evidence paraphrases (real prose). The remedy is semantic evidence matching plus human
annotation, not threshold tuning on the synthetic set. Reporting the transfer failure prevents
the synthetic 0.9959 from being misread as task competence — a misreading the reproducibility
literature warns against [@stodden2016] and that benchmark-validity critiques identify as
central [@bowman2021]. We release the negative result, the regeneration scripts and the
annotation gate so others can reproduce the failure and build on it.

## 7 Limitations

1. Real corpus is abstracts only (105 papers); other genres may transfer differently.
2. No human annotations yet: thresholds provisional, no precision number belongs in a paper.
3. causal_diff and modal_diff have zero variance on current data; reported, not used.
4. The synthetic fixture (90 sentences / 18 documents) is a fixture, not a benchmark.
5. Single retrieval backbone (character BM25); dense retrieval may transfer better and is future work.

## 8 Reproducibility

```bash
python -m unittest discover -s tests        # 206 tests
python scripts/make_synth.py                # 420 pairs, sha256 printed
python scripts/fetch_arxiv_corpus.py        # rebuild 105-paper / 708-sentence corpus
python scripts/build_real_pairs.py --limit 200
python scripts/compute_kappa.py             # exits 2 when no labels exist
```

Python 3.10+, standard library + numpy. CI runs the 206 tests on Python 3.10/3.11/3.12, checks
the synthetic sha256, the documented CLI ranking (ja03 at 9.7566 for "AUC 検出器"), and the
kappa exit code. The real corpus is regenerated, not committed, keeping provenance checkable.

## References
