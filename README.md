# Evidex

**A claim–evidence tracer for Japanese and Chinese policy documents.**

Evidex takes one claim and a set of retrieved sentences, and says which sentence
actually carries the claim: `SUPPORT`, `CONTRADICT`, `INSUFFICIENT` or
`IRRELEVANT`. Retrieval gives you plausible sentences. Evidex asks the next
question — *is this sentence evidence for this claim, or just text about the same
topic?*

Most systems collapse the four cases into one relevance score. That is where
reports break: a sentence that says the opposite is highly relevant and is not
support. Evidex keeps them apart, and it does so with twelve features a person
can read and audit.

## Why this exists

A literature review is a chain of claims, each with a citation attached. The
failure mode is quiet: the citation is about the topic, so nobody checks whether
it says what the claim says. Evidex is built for the checking step, in the two
languages I work in.

## Where it sits

Four stages, each validating the one before it:

| Stage | Question | Status |
| --- | --- | --- |
| W1 | Can I retrieve, and prove the retrieval is arithmetic I can re-derive by hand? | **done, 47 tests** |
| W2 | Does each candidate feature actually separate the four labels? | **done, 138 tests** |
| W3 | Do the features, combined, beat retrieval-only ranking on held-out documents? | next |
| W4 | Does the result survive real PDFs, where a citation crosses pages? | next |

The ordering is deliberate. A model trained on features nobody checked is a
number with a citation attached.

## The four labels

Given a claim *C* and a sentence *S* from the retrieved context:

- **SUPPORT** — *S* asserts *C*. Numbers and named entities survive unchanged.
- **CONTRADICT** — *S* asserts something incompatible with *C*: a different
  number, the opposite polarity, a wider quantifier, a different time.
- **INSUFFICIENT** — *S* is on topic but carries no finding. Background,
  definitions, method descriptions. The case a retriever ranks first.
- **IRRELEVANT** — *S* is not about *C* at all.

The distinction between INSUFFICIENT and IRRELEVANT is the one retrieval cannot
make, and the one a reader needs: "this document does not answer your question"
is a different message from "this document is about something else".

## The twelve features

Each is a pure function of the claim, the sentence and an explicit context dict.
No feature reads `label` or `generator`: `tests/test_features.py` passes both
through `ctx` and asserts not a single value moves.

| Feature | Range | What it measures |
| --- | --- | --- |
| `num_match` | 0–1 | Jaccard overlap of the two number sets |
| `num_conflict` | 0–1 | both sides carry numbers and the value sets are disjoint |
| `neg_diff` | −1, 0, 1 | which side is negated (0 = neither or both) |
| `quant_diff` | −2…2 | quantifier level, claim minus sentence |
| `entity_overlap` | 0–1 | share of claim entities present in the sentence |
| `entity_conflict` | 0/1 | claim has an entity the sentence lacks, and the sentence names a different one |
| `causal_diff` | −2…2 | causal-connective level, claim minus sentence |
| `modal_diff` | −2…2 | modality level (must / should / may), claim minus sentence |
| `para_distance` | 0/1/2 | same paragraph / same document / different document |
| `len_norm` | ≥0 | sentence length ÷ corpus average |
| `bm25_norm` | 0–1 | claim→sentence BM25 ÷ the best score for that claim |
| `time_conflict` | 0/1 | exclusive years on both sides, or future vs past on the same event |

Two of these carry a decision worth naming.

`num_conflict` is **set-based, not positional**: `2020 2023` against `2023 2020`
is not a conflict, because the sentence asserts the same two values in a
different order. A positional comparison would flag it, and a positional
comparison would be wrong.

`para_distance` returns **1 (unknown)** when the context carries no structure,
not 0. The original version defaulted to 0 — "same paragraph" — which meant
"missing evidence" read as the strongest proximity signal in the matrix. A
missing value must not look like a finding.

## The synthetic set

`data/synth.jsonl` is generated, not annotated. Six generators, each a controlled
perturbation of one real sentence from `data/corpus.sample.jsonl`:

| Generator | Label | What it changes |
| --- | --- | --- |
| `number` | CONTRADICT | shifts a numeral, keeping decimal places and the (0,1) range |
| `negation` | CONTRADICT | inserts a negation, whole predicate forms only |
| `quantifier` | CONTRADICT | widens 部分→所有, some→all, 一部→すべて |
| `paraphrase` | SUPPORT | swaps synonyms, numbers and entities must survive |
| `irrelevant` | IRRELEVANT | a sentence from another document, same language |
| `background` | INSUFFICIENT | a background sentence from the same document |

Three rules were bought with a first version that violated them:

1. **No cross-language substitution.** A Chinese quantifier inserted into a
   Japanese sentence (`一部の大学` → `すべて`) produces text a human reads as
   broken and a feature extractor reads as a contradiction for the wrong reason.
2. **No substring replacement without a boundary check.** `This is` → `Thnot is`
   and `some` → `allthing` both happened.
3. **No silent padding.** A corpus that cannot supply 100 well-formed variants
   reports the shortfall (180 pairs here) instead of copying what it has.

Current set: **420 pairs** (SUPPORT 60, CONTRADICT 160, INSUFFICIENT 100,
IRRELEVANT 100), duplicate rate **0.000**, `sha256 bff9c317…cc57d`. Regenerate
with `python scripts/make_synth.py --per-type 100 --seed 20261205`.

## The one number that is a warning, not a result

In `results/w2_report.md`, `bm25_norm` reaches AUC **1.000** against both SUPPORT
and CONTRADICT. That is not a good feature. It is a **constructive artefact**:
every generated claim contains its own sentence almost verbatim, so BM25 trivially
ranks that sentence first. The feature is measuring how the set was built, not
what a real claim looks like. `bm25_norm` must not be trusted until a set exists
whose claims are written independently of their evidence.

I am keeping the number in the report rather than hiding it, because the whole
point of the project is the audit trail.

## Quick start

```bash
pip install -r requirements.txt   # empty: standard library only

python -m unittest discover -s tests          # 138 tests

python -m evidex.cli index --corpus data/sample.jsonl --out index.json
python -m evidex.cli search --index index.json --query "AUC 検出器" --k 3
python -m evidex.cli eval --index index.json --queries data/queries.jsonl

python scripts/make_synth.py                  # 420 pairs, sha256 printed
python scripts/feature_signal.py              # per-label means and AUC
```

## Repository layout

```
evidex/
  text.py        normalization, tokenizers, numbers, negation, quantifiers, entities
  index.py       inverted index, positional postings, save/load
  bm25.py        BM25 over either tokenizer, with an explain() trace
  features.py    the twelve features, one function each
  synth.py       six perturbation generators and the set builder
  audit.py       random-sample audit table, precision report
  cli.py         index / search / eval / audit
scripts/
  make_synth.py  build data/synth.jsonl and the statistics
  feature_signal.py  per-label feature means and univariate AUC
results/
  w2_report.md   the stage-2 report, including what failed
```

## Verification

Nothing in this repository is asserted from memory. W1's BM25 value
(`0.902317`) is re-derived by hand in `tests/test_bm25.py`: N=2, df=1,
idf=ln 2, avgdl=2.5, dl=3, tf=2 → norm 1.301775 → score 0.902317, asserted to
nine decimal places. The synthetic set's `sha256` is printed by the generator and
recorded in the report, so "I ran it" is checkable.

138 tests: `text` 14, `index` 11, `bm25` 17, `persistence` 5, `features` 54,
`synth` 37.

## Limits

- The corpus is 90 sentences across 6 synthetic documents. It is a fixture, not
  a benchmark. Every number above is about the code, not about Japanese or
  Chinese policy writing.
- The synthetic set validates the generators and the features. It cannot
  validate the task, because the claims were built from the evidence.
- `causal_diff` and `modal_diff` have zero variance on this fixture: almost no
  causal connectives or modal verbs in 90 sentences. They are untested in
  practice, and the report says so.
- Annotations for a real set do not exist yet. Until they do, no precision number
  here should be quoted as a result.

## Reference points

The framing borrows from claim verification work (FEVER, SciFact, vitaminC) and
from the Japanese and Chinese NLP venues where I intend to present this. The
feature set is deliberately classical: the contribution is the audit trail and
the INSUFFICIENT/IRRELEVANT split, not a new encoder.

## License

MIT. See `LICENSE`.
