# Stage 2 report — features, generators, and what the numbers do not say

Scope: W2 only. W1 (retrieval, 47 tests) is described in `REPORT.md`.
Environment: standard library only, Python 3.10+.

---

## 1. Test status

```
python -m unittest discover -s tests
Ran 138 tests — OK
```

| File | Tests | Covers |
| --- | --- | --- |
| `test_text.py` | 14 | normalization, tokenizers, numbers, negation counting |
| `test_index.py` | 11 | postings, positions, save/load |
| `test_bm25.py` | 17 | hand-computed score, k1=0 and b=0 degenerations |
| `test_persistence.py` | 5 | round-trip integrity of the index |
| `test_features.py` | 54 | one hand-computable case per feature, plus the leakage pin |
| `test_synth.py` | 37 | each generator's legality rules, builder invariants |

---

## 2. The six defects in the first implementation

All six were found from the package's own output, not by reading its code. Each
has a regression test in `tests/test_synth.py`.

| # | Defect | Instance produced | Why it matters |
| --- | --- | --- | --- |
| 1 | cross-language substitution | Chinese quantifier inside a Japanese sentence: `一部の大学` → `すべて` | the sentence is broken, so the contradicted pair is contradicted for the wrong reason |
| 2 | substring replacement without a boundary | `This is` → `Thnot is`; `some` → `allthing` | manufactures a typo, not a negative example |
| 3 | synonym pairs that break inflection | `比較した` → `比べした`; `明記` → `書き示ししていない` | Japanese morphology collapses; the label no longer means anything |
| 4 | overlapping quantifier keys | `大部分` → `大所有` | a short key cuts a long word |
| 5 | self-defeating widening | `只有少数` → `只有多数` | the widened sentence negates itself |
| 6 | silent padding | 155 duplicate pairs, unannounced | the set shrinks implicitly and the count lies |

What the rewrite actually changes is not the bug list but the rule: a substitution
must carry its own legality condition. Latin replacements are word-bounded;
Japanese replacements are whole predicate forms; quantifiers use longest-match
with a consumption mask; restrictive frames (只有 / only / だけ / のみ) are skipped;
proportions move only inside (0, 1).

---

## 3. The synthetic set

Seed `20261205`, `--per-type 100`:

| Quantity | Value |
| --- | --- |
| pairs | 420 |
| SUPPORT | 60 |
| CONTRADICT | 160 |
| INSUFFICIENT | 100 |
| IRRELEVANT | 100 |
| duplicate rate | 0.000 |
| shortfall | 180 |
| `sha256` | `2f3a7b5a3aecb27bbf8965c938fa2ddfdbe213e236d26d2c9fea74d47da060ae` |

Available unique variants per generator: number 118, negation 44, quantifier 16,
paraphrase 60, irrelevant 1380, background 108. The shortfall is concentrated in
`quantifier` (16 of 100) — a 90-sentence fixture only contains 16 places where a
weak quantifier can be legally widened. It is reported, not padded.

For comparison, the first implementation reported 600 pairs with the same seed,
a duplicate rate of 0.258 (155 duplicated pairs), and a different `sha256`. Those
numbers are real; they describe a set that reaches 100 per generator by copying.

---

## 4. Feature means by label

`scripts/feature_signal.py`, 420 pairs. Not a model.

| Feature | SUPPORT | CONTRADICT | INSUFFICIENT | IRRELEVANT |
| --- | --- | --- | --- | --- |
| `num_match` | 0.5167 | 0.1708 | 0.0000 | 0.0000 |
| `num_conflict` | 0.0000 | 0.5625 | 0.0100 | 0.0800 |
| `neg_diff` | 0.0000 | 0.2812 | −0.0300 | 0.0500 |
| `quant_diff` | 0.0000 | 0.1375 | −0.0400 | 0.0200 |
| `entity_overlap` | 0.1500 | 0.1688 | 0.0000 | 0.0100 |
| `entity_conflict` | 0.0000 | 0.0000 | 0.1800 | 0.0700 |
| `causal_diff` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `modal_diff` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `para_distance` | 0.0000 | 0.0000 | 0.6700 | 2.0000 |
| `len_norm` | 0.9940 | 1.2522 | 0.8503 | 0.9420 |
| `bm25_norm` | 1.0000 | 1.0000 | 0.1138 | 0.0892 |
| `time_conflict` | 0.0000 | 0.6250 | 0.0100 | 0.0700 |

## 5. Univariate AUC

| Feature | CON vs SUP | CON vs INS |
| --- | --- | --- |
| `num_match` | 0.3318 | 0.6062 |
| `num_conflict` | 0.7812 | 0.7762 |
| `neg_diff` | 0.6375 | 0.6417 |
| `quant_diff` | 0.5500 | 0.5590 |
| `entity_overlap` | 0.5094 | 0.5844 |
| `entity_conflict` | 0.5000 | 0.4100 |
| `causal_diff` | 0.5000 | 0.5000 |
| `modal_diff` | 0.5000 | 0.5000 |
| `para_distance` | 0.5000 | 0.1650 |
| `len_norm` | 0.6255 | 0.7113 |
| `bm25_norm` | 0.5000 | 1.0000 |
| `time_conflict` | 0.8125 | 0.8075 |

---

## 6. What these numbers mean, and what they do not

**They mean** the extractor moves in the intended direction. `num_match` at
0.332 is below 0.5 because it belongs to SUPPORT (higher is support); read it
inverted — 0.668 as a CON-vs-SUP discriminator. `time_conflict` at 0.813 and
`num_conflict` at 0.781 are the strongest single signals, which is what the design
predicted: numbers and years are where a contradiction is cheapest to check and
hardest to argue about.

**They do not mean** the system works. Four limits:

1. **`bm25_norm` is an artefact.** AUC 1.000 against both SUPPORT and CONTRADICT,
   and 0.114 against INSUFFICIENT. Generated claims are near-copies of their own
   sentence, so BM25 ranks that sentence first by construction. This feature must
   not be trusted, quoted, or fed to a model until claims exist that were written
   independently of the evidence. It measures the builder, not the language.
2. **`causal_diff` and `modal_diff` are untested.** Zero variance across 420 pairs:
   the 90-sentence fixture has almost no causal connectives or modal verbs. Zero
   variance means AUC 0.500 by definition. These are not validated features; they
   are unexercised code.
3. **`entity_conflict` fires only on INSUFFICIENT** (mean 0.180, CON 0.000). The
   generator never produces an entity-swap negative, so the feature's headline use
   case — two different institutions, same claim shape — is not in the data.
4. **The set validates the pipeline, not the task.** A synthetic pair cannot tell
   you whether the task is well posed. Only annotations written by a person reading
   real documents can do that.

---

## 7. Reproduce

```bash
python -m unittest discover -s tests                       # 138 tests
python scripts/make_synth.py --per-type 100 --seed 20261205  # sha256 printed
python scripts/feature_signal.py                            # tables above
```

`data/synth.jsonl` is gitignored: it is 104 KB of regenerable data, and the seed
reproduces it exactly — running the same command twice yields the same `sha256`.
