# W1 report — index, BM25, audit trail

Stage 1 of `evidex`. Everything below was produced by running the code in this repository on
2026-12-05; no number is estimated.

## Deliverables

| Item | Result |
| --- | --- |
| Modules | `text.py`, `index.py`, `bm25.py`, `audit.py`, `cli.py` |
| Tests | 47, all passing (`python -m unittest discover -s tests`) |
| Sample corpus | 18 sentences, EN / JA / mixed, authored for this repo |
| Index size on sample | 441 distinct character-bigram terms, avgdl 50.61, dl range 28–80 |
| Index file | UTF-8 JSON, reloads to identical scores |

## Verification, not assertion

The BM25 implementation is checked against values computed by hand rather than against itself.
For the corpus `d1 = "alpha beta alpha"`, `d2 = "beta gamma"`, query `alpha`:

- `N = 2`, `df(alpha) = 1`, `idf = ln(1 + (2 − 1 + 0.5)/(1 + 0.5)) = ln 2 ≈ 0.693147`
- `avgdl = 2.5`, `dl(d1) = 3`, `tf = 2`
- `norm = 2 × 2.2 / (2 + 1.2 × (1 − 0.75 + 0.75 × 3/2.5)) = 4.4 / 3.38 ≈ 1.301775`
- `score = 0.693147 × 1.301775 ≈ 0.902317`

`tests/test_bm25.py::test_hand_computed_score` asserts this to 9 decimal places. Two degenerate
settings pin the formula's shape: `k1 = 0` must collapse the score to the bare idf, and `b = 0` must
remove length normalisation, leaving `1.375 × idf`. Both are separate assertions.

Behaviour that a correct implementation must have and a plausible one often lacks:

- a term repeated twice in a query does not double its weight (`dedupe_query=True`);
- a two-document tie ranks by `doc_id`, not by insertion order;
- a punctuation-only document contributes no terms and does not break `avgdl`;
- fullwidth `ＡＩ` and ASCII `ai` land on the same postings after NFKC folding;
- a single-character segment keeps a unigram, so a one-character query is still findable;
- no bigram is generated across a punctuation or whitespace boundary.

## Numbers from the sample run

```
built index.json: 18 docs, 441 terms, avgdl=50.61, tokenizer=char_bigrams
query "生成AI 利用"  -> ja01 8.0283, ja02 7.8784, ja04 2.5316, en08 0.9609
query "AUC 検出器"   -> ja03 9.7566, en03 3.2262
```

These are ranking sanity checks on self-authored sentences. They are **not** retrieval-quality
measurements: there is no labelled relevance judgement behind them, and the corpus was written to
exercise branches of the code. Reporting them as recall or MRR would be dishonest.

## Known limitations at this stage

1. **Cross-script bigram noise.** `生成AI` produces `成a`, which matches English text containing `a`.
   This is the price of tokeniser-free indexing and shows up in the trace, where it can be inspected
   and filtered downstream.
2. **No length prior beyond BM25.** A long sentence mentioning many claim terms can outrank a short,
   decisive one. Stage 2 adds a sentence-length feature and a distance feature precisely because BM25
   cannot see them.
3. **No semantics at all.** `increase` and `decrease` are equally distant from each other. Stage 2's
   numeric-agreement and negation features exist to supply that, without a dense encoder.
4. **Single-language IDF.** English and Japanese share one document population, so df mixes the two.
   A per-language df is a candidate ablation, not a fix applied now.
5. **`df` is exact, not approximate.** Postings are Python dicts; fine at 10⁴ documents, not at 10⁷.

## Next

W2: the interpretable feature layer (12 features) plus the synthetic perturbation set with fixed
seeds. The synthetic set is what makes the feature work measurable — each claim is derived from a
source sentence by a controlled edit (number changed, negation inserted, quantifier weakened), so the
label is a property of the edit, not of an annotator's mood.
