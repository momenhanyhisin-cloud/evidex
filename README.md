# evidex — an auditable claim/evidence retrieval kernel

**Ask a sentence a question. Get back the sentence that supports or contradicts it — with the arithmetic shown.**

`evidex` is the retrieval core of a claim–evidence tracer. Given a claim, it ranks candidate
source sentences, and for every ranked sentence it reports *which query terms contributed how much*.
Nothing in the ranking is decided by a black box, so a reviewer can recompute a score by hand and
disagree with it.

日本語の要約：主張を入力すると、それを支える／反駁する原文の一文を順位付きで返し、各語の寄与まで表示する検索器。
中国語摘要：输入一句主张，返回支撑或反驳它的原句；每条排名都附带可手算复核的逐词贡献。

## Why this exists

Modern claim–source retrieval is mostly a pipeline of BM25, multilingual dense retrieval, reciprocal
rank fusion, and an LLM pointwise reranker. That works, but the last step is opaque: the system tells
you *which* passage is relevant and cannot show *why* the sentence it picked beats the sentence next
to it. The reranker's explanation is generated after the decision, not used to make it.

`evidex` takes the opposite stance, which is also where the research question lives:

> If the reranking signal is a small set of interpretable features, can the explanation *be* the
> decision procedure rather than a story told afterwards?

Stage 1 (this repository, W1) builds the part everything else stands on: a tokeniser-free character
index, BM25, and a per-term audit trail.

## Quick start

No dependencies. Python 3.9+, standard library only.

```
python -m evidex.cli build data/sample.jsonl --out index.json
python -m evidex.cli query "AUC 検出器" --index index.json --k 2 --trace
python -m unittest discover -s tests
```

The `--trace` flag prints the audit trail:

```
[1] ja03  score=9.7566  (dl=31, avgdl=50.6111, k1=1.2, b=0.75)
----------------------------------------------------------
  '検出'      tf=1   df=1   idf=2.5390  norm=1.1884  -> +3.0173
  '出器'      tf=1   df=1   idf=2.5390  norm=1.1884  -> +3.0173
  'au'      tf=1   df=3   idf=1.6917  norm=1.1884  -> +2.0104
  'uc'      tf=1   df=4   idf=1.4404  norm=1.1884  -> +1.7117
  total     +9.7566
```

Every number above is reproducible with a calculator: `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`,
`norm = tf(k1+1) / (tf + k1(1 - b + b·dl/avgdl))`, and the score is the sum of `idf × norm`.

## Design decisions, and the evidence behind them

**Character bigrams instead of word segmentation.** Japanese and Chinese are written without spaces,
and a naive whitespace split makes every Japanese document a single token — BM25 then returns zero for
every query, silently. Reported measurements: Japanese BM25 rising from 0.643 to 0.689 after switching
from whole-string matching to character bigrams, and `.split()`-based pipelines producing all-zero
scores without raising an error. Classic NTCIR-9 findings point the same way: CJK character n-grams
help recall, morphological analysers risk over- and under-segmentation. The cost is that bigrams cross
script boundaries (`生成AI` yields `成a`); this noise is visible in the trace above rather than hidden.

**A hand-computable scoring formula.** BM25 with `k1=1.2, b=0.75` and a positive idf variant that cannot
go negative. Query terms are deduplicated by default, because a word repeated in a claim is a property
of the sentence, not extra evidence.

**Deterministic ordering.** Ties break on `doc_id`. Two runs on the same index produce byte-identical
rankings, which is a precondition for any claim about a system's behaviour.

**JSON round-trip.** An index serialises to UTF-8 JSON and reloads to identical scores, so a reported
number can be regenerated from a file instead of from a live process.

## What is here

| Path | Role |
| --- | --- |
| `evidex/text.py` | normalisation (NFKC, casefold, whitespace), word tokens, character bigrams, tokeniser registry |
| `evidex/index.py` | inverted index: postings, document lengths, `df`, `avgdl`, JSON save/load |
| `evidex/bm25.py` | BM25 with per-term contributions, `explain()`, deterministic `search()` |
| `evidex/audit.py` | renders an audit trail a human can check |
| `evidex/cli.py` | `build` / `query` / `stats` |
| `tests/` | 47 standard-library tests, including hand-computed BM25 values |
| `data/sample.jsonl` | 18 short self-authored sentences (EN / JA / mixed) for smoke tests |

## Status

W1 complete: 47 tests passing, CLI verified end to end on the sample corpus
(18 documents, 441 character-bigram terms, avgdl 50.61).

Planned, in order: interpretable feature extraction (numeric agreement and conflict, negation cues,
quantifier strength, entity overlap, causal connectives, modality, distance, length, temporal
conflict), a numpy logistic reranker with L2 and 5-fold CV, Platt calibration reported at a fixed 5%
false-positive rate, a synthetic perturbation set plus a hand-labelled set with Cohen's κ, ablations,
and the audit report.

## Reference points

The design above is not a preference; each choice has a source that can be opened and argued with.

- Dmonte, Oruche, Zampieri, Calyam, Augenstein. *Claim Verification in the Age of Large Language
  Models: A Survey.* ACL SRW 2026. <https://aclanthology.org/2026.acl-srw.2.pdf> — reports that RAG
  degrades on long or complex claims and that recent systems move to claim decomposition, multi-round
  retrieval, and fine-grained span retrieval.
- *SciClaimSeekers*, CheckThat! 2026, arXiv:2607.24803 — BM25 + multilingual E5 + reciprocal rank
  fusion (k = 60) + a 14B pointwise reranker; dev MRR@5 64.36, which the authors report as 13.67 points
  above BM25 alone. This is the pipeline `evidex` is positioned against: strong, and opaque at the last
  step.
- *Scientific Claim–Source Retrieval Revisited: Style Transfer and Re-Ranking*, arXiv:2607.15875 —
  uses attribution and entity overlap as reranking signals and notes that attribution as a
  claim–source reranking signal is still largely unexplored. That gap is the opening for an
  interpretable feature set.
- *GroundedGEO: Auditing the Evidence Gap in Generative Search Rankings*, arXiv:2609.25189 — argues
  that evidence status is a claim–evidence relation rather than a text property, and penalises
  query-relevant claims that lack support in a supplied packet, measured on a frozen listwise LLM
  ranker. The framing is close to this project's; the detector there is an LLM judge, which is exactly
  the opaqueness `evidex` tries to remove.
- *HNR-DAC*, NLPCC 2026 Task 10 Track 2 — hard-negative reranking, training on the non-gold
  paragraphs a base reranker finds most confusable, reports 97.21% Hit@3. This sets the bar for W2's
  negatives: near-miss perturbations, not random sentences.
- *Claim-Dissector* — interpretable joint re-ranking and veracity prediction; its transparency comes
  from per-sentence probabilities, which show where the model looked but not a criterion a reader can
  recompute. The distinction matters when a decision has to be defended.
- Preprints 202610.1910, <https://www.preprints.org/manuscript/202610.1910> — Japanese BM25 improving
  from 0.643 to 0.689 when whole-string matching is replaced by character bigrams.
- NTCIR-9 (RMIT / Gunma) — CJK character n-grams raise recall, word segmentation raises precision,
  and morphological analysers carry both over- and under-segmentation risk.

## Scope and honesty

The sample corpus here is written by the author to exercise the code, not to measure anything. No
retrieval-quality number is reported in this repository yet, and none should be inferred from the
example above. Copyrighted full texts are not redistributed; the evaluation corpora will be built from
arXiv abstracts and Japanese Wikipedia leads under their respective licences.

## Licence

MIT.
