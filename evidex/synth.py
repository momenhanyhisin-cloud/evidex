"""Controlled perturbation generators for the synthetic set.

Six generators, four labels:

    number      -> CONTRADICT
    negation    -> CONTRADICT
    quantifier  -> CONTRADICT
    paraphrase  -> SUPPORT
    irrelevant  -> IRRELEVANT
    background  -> INSUFFICIENT

Three rules govern this module, all learned from a first version that produced
fluent-looking garbage:

1. No cross-language substitution. Widening a Chinese quantifier inside a
   Japanese sentence (一部 -> 所有) gives text a human reads as broken, and a
   feature extractor reads as a contradiction for the wrong reason.
2. No substring replacement without a boundary check. Replacing "is" inside
   "This", or "some" inside "something", manufactures a label instead of an
   example.
3. No silent padding. A corpus that cannot supply 100 well-formed variants of a
   perturbation does not get to pretend it did; the shortfall is reported.

Every generator enumerates its legal variants; the builder de-duplicates and
samples without replacement.
"""

from __future__ import annotations

import random
import re

from . import text as T

LABELS = ("SUPPORT", "CONTRADICT", "INSUFFICIENT", "IRRELEVANT")
GENERATORS = ("number", "negation", "quantifier", "paraphrase", "irrelevant", "background")

_CN_ONES = "零一二三四五六七八九"


def int_to_cn(n: int) -> str:
    if n < 10:
        return _CN_ONES[n]
    if n < 20:
        return "十" + (_CN_ONES[n % 10] if n % 10 else "")
    tens, ones = divmod(n, 10)
    return _CN_ONES[tens] + "十" + (_CN_ONES[ones] if ones else "")


_ARABIC = re.compile(r"\d+(?:\.\d+)?")
_CN_NUM = re.compile(r"[零一二两三四五六七八九十百千万]{2,}")


# ---------------------------------------------------------------- number

def number_variants(sentence: str) -> list[str]:
    """Shift every Arabic and Chinese numeral by several deltas.

    Precision is preserved: a decimal keeps its decimal places. A proportion
    stays a proportion — 0.93 + 1 = 1.93 is a different kind of number, not a
    perturbed one, so values in (0, 1] move by hundredths and stop below 1.
    """
    out: list[str] = []
    for m in _ARABIC.finditer(sentence):
        raw = m.group(0)
        value = float(raw)
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        deltas = (0.01, 0.02, 0.03, 0.05, 0.07) if decimals and 0 < value <= 1 else (1, 2, 3, 4, 5, 7)
        for delta in deltas:
            new = value + delta
            if decimals and value <= 1 and new >= 1:
                continue
            replacement = f"{new:.{decimals}f}" if decimals else str(int(new))
            if replacement == raw:
                continue
            out.append(sentence[:m.start()] + replacement + sentence[m.end():])
    for m in _CN_NUM.finditer(sentence):
        values = T.extract_numbers(m.group(0))
        if not values:
            continue
        for delta in (2, 3, 4, 6):
            new = int(values[0]) + delta
            if 1 <= new <= 99:
                out.append(sentence[:m.start()] + int_to_cn(new) + sentence[m.end():])
    return out


def perturb_number(sentence: str, rng: random.Random) -> str | None:
    variants = number_variants(sentence)
    return rng.choice(variants) if variants else None


# ---------------------------------------------------------------- negation

# Chinese patterns that carry a verb, so 不-insertion keeps the sentence whole.
_NEG_PAIRS_ZH = [
    ("允许", "不允许"), ("支持", "不支持"), ("可以", "不可以"),
    ("存在", "不存在"), ("采用", "不采用"), ("建议", "不建议"),
    ("表明", "未表明"), ("要求", "不要求"), ("覆盖", "未覆盖"),
]
# 是 / 会 / 有 are deliberately absent: they live inside 但是, 社会, 所有, and the
# replacement reads as a typo rather than as a negated claim.
_ZH_PREFIX_OK = ("所有", "全部", "多数", "部分", "一项", "研究", "调查", "本文")

# Japanese replaces a whole predicate form, never a bare stem: 比較 -> 比べした
# is the failure this table exists to prevent.
_NEG_PAIRS_JA = [
    ("している", "していない"), ("していた", "していなかった"),
    ("している。", "していない。"), ("した。", "しなかった。"),
    ("する。", "しない。"), ("である。", "ではない。"), ("だ。", "ではない。"),
    ("求められる", "求められない"), ("明記されている", "明記されていない"),
    ("実施した", "実施しなかった"), ("公表された", "公表されなかった"),
]

_NEG_PAIRS_EN = [
    ("is", "is not"), ("are", "are not"), ("was", "was not"), ("were", "were not"),
    ("has", "has not"), ("have", "have not"), ("covers", "does not cover"),
    ("allows", "does not allow"), ("includes", "does not include"),
    ("supports", "does not support"), ("requires", "does not require"),
]


def negation_variants(sentence: str) -> list[str]:
    lang = T.detect_lang(sentence)
    out: list[str] = []
    if lang == "zh":
        for pos, neg in _NEG_PAIRS_ZH:
            start = 0
            while True:
                i = sentence.find(pos, start)
                if i < 0:
                    break
                out.append(sentence[:i] + neg + sentence[i + len(pos):])
                start = i + 1
        if not out and sentence.startswith(_ZH_PREFIX_OK):
            out.append("并非" + sentence)
        return out
    if lang == "ja":
        for pos, neg in _NEG_PAIRS_JA:
            i = sentence.find(pos)
            if i >= 0:
                out.append(sentence[:i] + neg + sentence[i + len(pos):])
        return out
    for pos, neg in _NEG_PAIRS_EN:
        for m in re.finditer(rf"(?<![A-Za-z]){pos}(?![A-Za-z])", sentence):
            out.append(sentence[:m.start()] + neg + sentence[m.end():])
    if not out:
        out.append("It is not the case that " + sentence[:1].lower() + sentence[1:])
    return out


def insert_negation(sentence: str, rng: random.Random) -> str | None:
    variants = negation_variants(sentence)
    return rng.choice(variants) if variants else None


# ---------------------------------------------------------------- quantifier

# Widening has to keep the sentence grammatical, so each language states the
# condition under which the swap is legal.
_QUANT_ZH = {
    "部分": ["所有", "多数"], "一些": ["所有", "多数"], "少数": ["多数"],
    "个别": ["多数"], "多数": ["所有"], "大多": ["所有"], "大部分": ["所有"],
}
_QUANT_JA = {
    "一部の": ["すべての", "多くの"], "多くの": ["すべての"], "大半の": ["すべての"],
    "一部": ["すべて", "多く"], "多く": ["すべて"],
}
_QUANT_EN_WEAK = ("some", "several", "a few", "most", "many")
_QUANT_EN_STRONG = {
    "some": ["all", "most"], "several": ["most"], "a few": ["most"],
    "most": ["all"], "many": ["most"],
}
# A quantifier followed by one of these modifies a predicate, not a noun phrase;
# widening gives "all has not yet …".
_ZH_ADVERB_AFTER = set("尚已未都均也还正将会不没并则皆")
_EN_NOUN_TAIL = re.compile(r"((?:[a-z]+\s){0,2}[a-z]+s)\b")
_ZH_RESTRICTIVE = ("只有", "仅仅", "仅有", "只在", "不过", "充其量")


def _restricted(prefix: str, latin: bool = False) -> bool:
    """True when a restrictive frame makes widening contradictory or ungrammatical.

    只有少数 -> 只有多数 reads as "only the majority", which negates itself.
    """
    if latin:
        return bool(re.search(r"\b(?:only|just|merely)\s*$", prefix.strip(), re.I))
    return any(prefix.rstrip().endswith(w[-1]) and w in prefix[-3:] for w in _ZH_RESTRICTIVE)


def quantifier_variants(sentence: str) -> list[str]:
    lang = T.detect_lang(sentence)
    out: list[str] = []
    if lang == "zh":
        consumed = [False] * len(sentence)
        for weak in sorted(_QUANT_ZH, key=len, reverse=True):
            for m in re.finditer(re.escape(weak), sentence):
                if any(consumed[m.start():m.end()]):
                    continue
                for i in range(m.start(), m.end()):
                    consumed[i] = True
                nxt = sentence[m.end():m.end() + 1]
                if nxt and nxt in _ZH_ADVERB_AFTER:
                    continue
                if _restricted(sentence[:m.start()]) or _restricted(sentence[m.end():m.end() + 2]):
                    continue
                for strong in _QUANT_ZH[weak]:
                    out.append(sentence[:m.start()] + strong + sentence[m.end():])
        return out
    if lang == "ja":
        consumed = [False] * len(sentence)
        for weak in sorted(_QUANT_JA, key=len, reverse=True):
            for m in re.finditer(re.escape(weak), sentence):
                if any(consumed[m.start():m.end()]):
                    continue
                for i in range(m.start(), m.end()):
                    consumed[i] = True
                tail = sentence[m.end():m.end() + 4]
                if "だけ" in tail or "のみ" in tail:
                    continue
                if "のみ" in sentence[max(0, m.start() - 2):m.start()]:
                    continue
                for strong in _QUANT_JA[weak]:
                    out.append(sentence[:m.start()] + strong + sentence[m.end():])
        return out
    for weak in _QUANT_EN_WEAK:
        for strong in _QUANT_EN_STRONG.get(weak, []):
            for m in re.finditer(rf"(?<![A-Za-z]){weak}\s+of\s+", sentence):
                if _restricted(sentence[:m.start()], latin=True):
                    continue
                out.append(sentence[:m.start()] + strong + " of " + sentence[m.end():])
            for m in re.finditer(rf"(?<![A-Za-z]){weak}\s+", sentence):
                if not _EN_NOUN_TAIL.match(sentence, m.end()):
                    continue
                if _restricted(sentence[:m.start()], latin=True):
                    continue
                out.append(sentence[:m.start()] + strong + " " + sentence[m.end():])
    return out


def drop_quantifier(sentence: str, rng: random.Random) -> str | None:
    """Widen a weak quantifier (the pair's label is CONTRADICT)."""
    variants = quantifier_variants(sentence)
    return rng.choice(variants) if variants else None


# ---------------------------------------------------------------- paraphrase

# Whole forms only, chosen so the part of speech and the inflection survive.
# Bare stems (比較 -> 比べ) break the した that follows them.
_SYNONYMS_ZH = [
    ("显示", "表明"), ("表明", "显示"), ("建议", "提议"), ("采用", "使用"),
    ("覆盖", "涵盖"), ("指出", "提到"), ("认为", "主张"), ("包括", "包含"),
    ("提升", "提高"), ("仍然", "依然"), ("迅速", "快速"), ("说明", "指出"),
    ("增加", "上升"), ("减少", "下降"), ("提醒", "提示"), ("多数", "大多数"),
]
_SYNONYMS_JA = [
    ("調査", "調べ"), ("指針", "ガイドライン"), ("整備", "準備"),
    ("明記", "記載"), ("求められる", "必要とされる"), ("実施した", "行った"),
    ("公表された", "発表された"), ("比較した", "比べた"), ("回答した", "答えた"),
    ("変更した", "変えた"), ("増加した", "増えた"), ("減少した", "減った"),
]
_SYNONYMS_EN = [
    ("shows", "indicates"), ("found", "reported"), ("covers", "includes"),
    ("recommend", "suggest"), ("used", "employed"), ("increased", "rose"),
    ("require", "call for"), ("examines", "analyses"), ("flagged", "identified"),
    ("allowed", "permitted"), ("admitted", "confirmed"), ("advise", "urge"),
    ("reviewed", "examined"), ("reported", "stated"), ("mention", "note"),
]


def _synonym_table(lang: str) -> list[tuple[str, str]]:
    return {"zh": _SYNONYMS_ZH, "ja": _SYNONYMS_JA, "en": _SYNONYMS_EN}[lang]


def _synonym_subsets(sentence: str, lang: str, max_k: int = 2) -> list[list[tuple[str, str]]]:
    table = _synonym_table(lang)
    if lang == "en":
        candidates = [p for p in table if T._word_re(p[0]).search(sentence)]
    else:
        candidates = [p for p in table if p[0] in sentence]
    if not candidates:
        return []
    subsets: list[list[tuple[str, str]]] = []
    for i, item in enumerate(candidates):
        subsets.append([item])
        if max_k >= 2:
            for other in candidates[i + 1:]:
                subsets.append([item, other])
    return subsets


def paraphrase_variants(sentence: str) -> list[str]:
    lang = T.detect_lang(sentence)
    out: list[str] = []
    numbers = sorted(T.extract_numbers(sentence))
    entities = T.extract_entities(sentence)
    for subset in _synonym_subsets(sentence, lang):
        candidate = sentence
        for src, dst in subset:
            if lang == "en":
                candidate = T._word_re(src).sub(dst, candidate, count=1)
            else:
                candidate = candidate.replace(src, dst, 1)
        if candidate == sentence:
            continue
        # Hard constraint: numbers and entities must survive the rewrite.
        if sorted(T.extract_numbers(candidate)) != numbers:
            continue
        norm = T.normalize(candidate)
        if any(ent not in norm for ent in entities):
            continue
        out.append(candidate)
    return out


def paraphrase(sentence: str, rng: random.Random) -> str | None:
    variants = paraphrase_variants(sentence)
    return rng.choice(variants) if variants else None


# ---------------------------------------------------------------- builder

def _enumerate(pool: list[dict], variant_fn) -> list[tuple[str, str]]:
    """All unique (claim, sentence) pairs a generator can produce."""
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for row in pool:
        for claim in variant_fn(row["text"]):
            key = (claim, row["text"])
            if key in seen or claim.strip() == row["text"].strip():
                continue
            seen.add(key)
            out.append((claim, row["text"]))
    return out


def build_pairs(corpus: list[dict], per_type: int, seed: int,
                allow_duplicates: bool = False) -> tuple[list[dict], dict]:
    """Generate a synthetic set: up to `per_type` unique pairs per generator.

    The `generator` field is provenance only; the feature extractor never
    receives it.
    """
    rng = random.Random(seed)
    by_doc: dict[str, list[dict]] = {}
    for row in corpus:
        by_doc.setdefault(row["doc_id"], []).append(row)

    pool = [row for row in corpus if row.get("role") != "bg"]
    if not pool:
        raise ValueError("corpus has no non-background sentences")

    stats: dict = {
        "requested_per_type": per_type,
        "produced": {g: 0 for g in GENERATORS},
        "available_unique": {},
        "shortfall": 0,
        "duplicates_kept": 0,
        "allow_duplicates": allow_duplicates,
    }

    plan: dict[str, tuple[str, list[tuple[str, str]]]] = {}
    plan["number"] = ("CONTRADICT", _enumerate(pool, number_variants))
    plan["negation"] = ("CONTRADICT", _enumerate(pool, negation_variants))
    plan["quantifier"] = ("CONTRADICT", _enumerate(pool, quantifier_variants))
    plan["paraphrase"] = ("SUPPORT", _enumerate(pool, paraphrase_variants))

    # IRRELEVANT: a sentence from another document, in the same language.
    # Cross-language pairs are trivially irrelevant and would teach the model
    # "language mismatch" instead of "topical mismatch".
    irrelevant: list[tuple[str, str]] = []
    for row in pool:
        for other_doc, rows in by_doc.items():
            if other_doc == row["doc_id"]:
                continue
            for other in rows:
                if other.get("lang") and row.get("lang") and other["lang"] != row["lang"]:
                    continue
                irrelevant.append((other["text"], row["text"]))
    plan["irrelevant"] = ("IRRELEVANT", irrelevant)

    # INSUFFICIENT: a background sentence from the same document. Same topic, no
    # finding — the case a retriever ranks first and a reader cannot use.
    background: list[tuple[str, str]] = []
    for row in pool:
        for bg in by_doc[row["doc_id"]]:
            if bg["role"] == "bg":
                background.append((row["text"], bg["text"]))
    plan["background"] = ("INSUFFICIENT", background)

    pairs: list[dict] = []
    for generator in GENERATORS:
        label, candidates = plan[generator]
        unique = list(dict.fromkeys(candidates))
        stats["available_unique"][generator] = len(unique)
        rng.shuffle(unique)
        take = unique[:per_type]
        for claim, sentence in take:
            pairs.append({
                "pair_id": f"p{len(pairs) + 1:04d}",
                "claim": claim,
                "sentence": sentence,
                "label": label,
                "generator": generator,
            })
        stats["produced"][generator] = len(take)
        shortfall = per_type - len(take)
        if shortfall > 0:
            stats["shortfall"] += shortfall
            if allow_duplicates and unique:
                for i in range(shortfall):
                    claim, sentence = unique[i % len(unique)]
                    pairs.append({
                        "pair_id": f"p{len(pairs) + 1:04d}",
                        "claim": claim,
                        "sentence": sentence,
                        "label": label,
                        "generator": generator,
                        "is_duplicate": True,
                    })
                    stats["produced"][generator] += 1
                    stats["duplicates_kept"] += 1

    return pairs, stats


def label_distribution(pairs: list[dict]) -> dict[str, int]:
    dist = {label: 0 for label in LABELS}
    for p in pairs:
        dist[p["label"]] += 1
    return dist


def duplicate_rate(pairs: list[dict]) -> float:
    """Share of pairs whose (claim, sentence) repeats an earlier pair."""
    seen: set[tuple[str, str]] = set()
    dup = 0
    for p in pairs:
        key = (p["claim"], p["sentence"])
        if key in seen:
            dup += 1
        else:
            seen.add(key)
    return dup / len(pairs) if pairs else 0.0


__all__ = [
    "LABELS",
    "GENERATORS",
    "int_to_cn",
    "number_variants",
    "perturb_number",
    "negation_variants",
    "insert_negation",
    "quantifier_variants",
    "drop_quantifier",
    "paraphrase_variants",
    "paraphrase",
    "build_pairs",
    "label_distribution",
    "duplicate_rate",
]
