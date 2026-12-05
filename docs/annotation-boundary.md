# Where the four labels stop being obvious

Annotators disagree at the seams, not in the middle. These are the seams in this
task, with real pairs from the repo's own data. Each rule is written so that two
people can apply it the same way, which is the only thing that makes a kappa
number mean anything.

## 1. CONTRADICT needs one substituted slot, not a different topic

> C: A national framework issued in **2025** covers some public universities but omits 12 private institutions.
> S: A national framework issued in **2024** covers some public universities but omits 12 private institutions.

Same sentence, one date moved. The sentence denies the claim, so CONTRADICT.
The test: can you point at the words that make the claim false? If you can point,
it is CONTRADICT. If you can only say "this is about something else", it is not.

> C: \u4e0d\u5efa\u8bae\u5c06AI\u4f7f\u7528\u58f0\u660e\u7eb3\u5165\u4f5c\u4e1a\u6a21\u677f\u3002
> S: \u5efa\u8bae\u5c06AI\u4f7f\u7528\u58f0\u660e\u7eb3\u5165\u4f5c\u4e1a\u6a21\u677f\u3002

One negator. CONTRADICT. Note that the sentence is not *hostile* to the claim; it
still counts, because a reader who believes the claim would be misled by it.

## 2. A weaker or stronger quantity is still the same proposition

> C: \u8abf\u67fb\u306b\u3088\u308c\u3070\u300120\u6821\u306e\u3046\u3061**\u591a\u304f\u306e**\u5927\u5b66\u3067\u306f\u6307\u91dd\u304c\u5206\u91ce\u3054\u3068\u306b\u3070\u3089\u3070\u3089\u3067\u2026
> S: \u8abf\u67fb\u306b\u3088\u308c\u3070\u300120\u6821\u306e\u3046\u3061**\u4e00\u90e8\u306e**\u5927\u5b66\u3067\u306f\u6307\u91dd\u304c\u5206\u91ce\u3054\u3068\u306b\u3070\u3089\u3070\u3089\u3067\u2026

Many against some, on the same 20 universities. This is CONTRADICT, not
INSUFFICIENT: the sentence asserts a narrower scope, and narrower scope denies
the wider one. Two annotators who split here will produce a kappa that measures
their reading of quantifier scope, not their reading of the evidence.

## 3. A synonym that keeps the numbers and the entities is SUPPORT

> C: Detection tools **identified** only several of the 200 texts that authors later admitted were generated.
> S: Detection tools **flagged** only several of the 200 texts that authors later admitted were generated.

identified / flagged. SUPPORT. The rule is mechanical: if every number and every
named entity matches and the predicate is a paraphrase, do not downgrade to
INSUFFICIENT just because the verb changed. Downgrading here is the single
easiest way to make a real corpus look mostly INSUFFICIENT.

## 4. INSUFFICIENT is about the claim's own predicate, not about length

> C: \u5b9e\u9a8c\u8986\u76d6\u4e24\u4e2a\u5b66\u671f\u3001\u56db\u4e2a\u73ed\u7ea7\u3002
> S: \u7ffb\u8bd1\u6559\u5b66\u5f3a\u8c03\u5bf9\u8bed\u4e49\u7ec6\u5fae\u5dee\u522b\u7684\u628a\u63e1\u3002

The sentence is on topic (teaching, translation) but says nothing about the two
semesters or the four classes. INSUFFICIENT. A short sentence is not
automatically insufficient, and a long one is not automatically sufficient: ask
only whether the claim's numbers, entities and predicate are addressed.

## 5. IRRELEVANT is a different question, not a missing answer

> C: A national framework issued in 2024 covers some public universities but omits 12 private institutions.
> S: Responses were collected over four weeks.

Nothing in the sentence could ever confirm or deny the claim, even with more
context. IRRELEVANT.

The boundary with INSUFFICIENT, stated as a question: *if the authors had written
one more sentence about this, would it be about the claim?* If yes,
INSUFFICIENT (the evidence exists somewhere, this sentence just does not carry
it). If no, IRRELEVANT.

## Applying this to the real corpus

On the 240 real pairs in `annotation/real/`, most same-abstract neighbour pairs
share almost no surface wording (`spans.locate` finds no exact matching term in
322 of 332 cases). That is not a defect of the pairs; it is what paraphrase looks
like. Annotate those by hand and expect a high INSUFFICIENT rate - a high rate
here is a finding about lexical overlap, not a mistake.
