"""Text normalisation, tokenisers, and the shallow lexical resources W2 needs.

Pure standard library only: this project must run on a machine with no numpy,
no morphological analyser, no model weights and no network.
"""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_WORD = re.compile(r"[0-9a-z]+")

# Anything that is not a letter, digit, kana, kanji or half-width katakana is a
# separator. This keeps Japanese text in one run (no spaces needed) while still
# cutting on punctuation.
_SEGMENT = re.compile(r"[^0-9a-z\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]+")


def normalize(text: str) -> str:
    """NFKC + casefold + whitespace collapse.

    NFKC first, so that full-width punctuation and letters become their
    half-width forms before any splitting happens.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def word_tokens(text: str) -> list[str]:
    """ASCII/alphanumeric words. Used for the English comparison baseline."""
    return _WORD.findall(normalize(text))


def char_bigrams(text: str) -> list[str]:
    """Overlapping character bigrams, computed inside each run of letters.

    Japanese, Chinese and Korean are written without spaces, so a word
    tokeniser either needs a morphological analyser (extra dependency, and its
    output is not always correct) or it silently produces one token per
    sentence. Bigrams need neither.

    Runs of length 1 are kept as unigrams, otherwise a single-character query
    could never match a single-character run.
    """
    out: list[str] = []
    for segment in _SEGMENT.split(normalize(text)):
        if not segment:
            continue
        if len(segment) == 1:
            out.append(segment)
            continue
        out.extend(segment[i : i + 2] for i in range(len(segment) - 1))
    return out


TOKENIZERS = {"char_bigrams": char_bigrams, "word": word_tokens}


def get_tokenizer(name: str):
    try:
        return TOKENIZERS[name]
    except KeyError:
        raise ValueError(f"unknown tokenizer {name!r}; available: {sorted(TOKENIZERS)}") from None


def count_chars(text: str) -> int:
    """Visible characters, spaces removed. Used by the length feature."""
    return len(normalize(text).replace(" ", ""))


# --------------------------------------------------------------------- numbers

_NUM = re.compile(r"\d+(?:\.\d+)?")
_CN_DIGIT = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_CN_RUN = re.compile(r"[零一二两三四五六七八九十百千万]{2,}")


def cn_to_int(run: str) -> int | None:
    """Convert a simple Chinese numeral run (e.g. 十二, 三十) to an int."""
    total, section, number = 0, 0, 0
    for ch in run:
        if ch in _CN_DIGIT:
            number = _CN_DIGIT[ch]
        elif ch in _CN_UNIT:
            unit = _CN_UNIT[ch]
            if number == 0:
                number = 1
            section += number * unit
            number = 0
        else:
            return None
    return total + section + number


def extract_numbers(text: str) -> list[float]:
    """Ordered numeric values found in the text.

    Arabic numerals are read directly; Chinese numerals are converted. Percent
    signs are ignored on purpose: 5% and 5 are not comparable as absolute
    values, and the feature that consumes this is about value identity.
    """
    s = normalize(text)
    found: list[tuple[int, float]] = [(m.start(), float(m.group(0))) for m in _NUM.finditer(s)]
    for m in _CN_RUN.finditer(s):
        value = cn_to_int(m.group(0))
        if value is not None:
            found.append((m.start(), float(value)))
    found.sort(key=lambda x: x[0])
    return [v for _, v in found]


# ------------------------------------------------------------------- language

_KANA = re.compile(r"[\u3040-\u30ff]")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def detect_lang(text: str) -> str:
    """'ja' when kana is present, else 'zh' when han characters are present, else 'en'.

    Han characters are shared by Chinese and Japanese, so kana is the only cheap
    signal that separates them without a model. A kanji-only Japanese sentence
    is read as Chinese; the lexicons are written so that this degrades rather
    than corrupts.
    """
    s = normalize(text)
    if _KANA.search(s):
        return "ja"
    if _CJK.search(s):
        return "zh"
    return "en"


# ------------------------------------------------------------------- lexicons

NEGATORS_ZH = ("不", "没", "没有", "未", "无", "非", "并非", "并未", "不是", "不能", "不会")
NEGATORS_JA = ("ない", "ません", "なかった", "ではない", "無い", "ず")
NEGATORS_EN = ("not", "no", "never", "none", "cannot", "without", "doesn't", "don't", "isn't")
NEGATORS = NEGATORS_ZH + NEGATORS_JA + NEGATORS_EN

# 不-words that are lexicalised and do not negate the proposition. Counting them
# as cues turns "不同" (different) into a false contradiction signal.
_NOT_NEGATION_ZH = (
    "不同", "不断", "不仅", "不少", "不得不", "不论", "不管", "不过",
    "差不多", "不如", "不久", "不时", "不住", "不料",
)

# 0 = some, 1 = most, 2 = all
QUANTIFIERS: list[tuple[str, int]] = [
    ("所有", 2), ("全部", 2), ("一切", 2), ("任何", 2), ("全都", 2),
    ("すべて", 2), ("全て", 2), ("全体", 2), ("every", 2), ("all", 2), ("always", 2),
    ("多数", 1), ("大多", 1), ("大部分", 1), ("大半", 1), ("多く", 1), ("most", 1),
    ("部分", 0), ("一些", 0), ("若干", 0), ("少数", 0), ("个别", 0), ("一部", 0),
    ("some", 0), ("several", 0), ("a few", 0),
]

CAUSAL = (
    "因为", "由于", "因此", "所以", "导致", "造成", "引起", "从而",
    "から", "ため", "ゆえに", "したがって",
    "because", "therefore", "thus", "cause", "lead to", "result in",
)

# 0 = may, 1 = should, 2 = must
MODALS: list[tuple[str, int]] = [
    ("必须", 2), ("务必", 2), ("一定要", 2), ("应当", 1), ("应该", 1),
    ("建议", 1), ("需要", 1), ("可以", 0), ("可能", 0), ("或许", 0),
    ("べき", 1), ("必要", 1), ("かもしれない", 0), ("must", 2),
    ("should", 1), ("ought", 1), ("may", 0), ("might", 0), ("can", 0),
]

FUTURE = ("将", "计划", "预计", "明年", "未来", "予定", "今後", "will", "plan", "next year")
PAST = ("已经", "已完成", "去年", "此前", "实施了", "実施した", "already", "has been")


def _word_re(word: str) -> re.Pattern:
    """Latin words need boundaries; CJK words must not have them."""
    if word.isascii():
        return re.compile(rf"(?<![a-z]){re.escape(word)}(?![a-z])")
    return re.compile(re.escape(word))


_LEXICON_CACHE: dict[tuple[str, ...], list[re.Pattern]] = {}


def _patterns(words: tuple[str, ...]) -> list[re.Pattern]:
    got = _LEXICON_CACHE.get(tuple(words))
    if got is None:
        got = [_word_re(w) for w in sorted(words, key=len, reverse=True)]
        _LEXICON_CACHE[tuple(words)] = got
    return got


def count_occurrences(text: str, words: tuple[str, ...]) -> int:
    """Longest match wins: 没有 is not counted twice, once as 没有 and once as 没."""
    s = normalize(text)
    consumed = [False] * len(s)
    total = 0
    for pat in _patterns(words):
        for m in pat.finditer(s):
            if any(consumed[m.start():m.end()]):
                continue
            for i in range(m.start(), m.end()):
                consumed[i] = True
            total += 1
    return total


def count_negations(text: str) -> int:
    """Negation cues with the lexicalised Chinese 不-words excluded.

    Language-specific counters are used because 不, ない and not do not share
    morphology: counting them through one alternation produces recurrences that
    cannot be traced back to a single cue.
    """
    s = normalize(text)
    count = 0
    for m in re.finditer("不", s):
        if s[m.start():m.start() + 2] in _NOT_NEGATION_ZH:
            continue
        count += 1
    for word in ("没", "未", "并非", "並非"):
        count += len(re.findall(word, s))
    for word in NEGATORS_JA:
        count += len(re.findall(re.escape(word), s))
    for word in NEGATORS_EN:
        count += len(_word_re(word).findall(s))
    return count


def max_level(text: str, table: list[tuple[str, int]]) -> int | None:
    """Highest strength level found in the text, or None when absent."""
    s = normalize(text)
    hits = [level for word, level in table if _word_re(word).search(s)]
    return max(hits) if hits else None


def has_any(text: str, words: tuple[str, ...]) -> bool:
    s = normalize(text)
    return any(_word_re(w).search(s) for w in words)


# ------------------------------------------------------------------- entities

STOP_ENTITIES = {
    "研究", "大学", "学生", "课程", "教学", "教育", "指南", "政策", "调查",
    "结果", "方法", "建议", "作者", "本文", "该文", "一项", "多数", "部分",
    "the", "and", "for", "with", "that", "this", "from", "study", "paper",
}

_LATIN_CAP = re.compile(r"\b[A-Z][A-Za-z]{2,}\b")
# Organisation / place names are the only CJK entities trusted without a NER
# model. Treating every 2-6 character run as an entity would make paraphrase
# checking impossible, because ordinary words would count as entities.
_ORG = re.compile(
    r"[\u4e00-\u9fff]{2,8}?(?:大学|学院|学校|高校|研究院|研究所|委员会|机构|组织|公司|集团|政府)"
)
_LEAD_PARTICLES = "的了在于和与及对把被从向"
# A prefix containing a numeral or a measure word is a description, not a name
# ("十二所高校"), so it must not be treated as one.
_NOT_A_NAME = set("零一二三四五六七八九十百千万两所个家项名位些多几每各")


def extract_entities(text: str) -> list[str]:
    """Shallow entity candidates: capitalised Latin words + CJK organisation names.

    Deliberately conservative. W2 needs a feature a reader can recompute, not a
    named-entity recogniser; a wrong entity is worse than a missed one, because
    it silently corrupts both `entity_overlap` and paraphrase validation.
    """
    ents: list[str] = []
    for m in _LATIN_CAP.finditer(text):
        token = m.group(0)
        if token.casefold() not in STOP_ENTITIES:
            ents.append(token.casefold())
    for m in _ORG.finditer(normalize(text)):
        token = m.group(0).lstrip(_LEAD_PARTICLES)
        if token in STOP_ENTITIES or len(token) < 3:
            continue
        if any(ch in _NOT_A_NAME for ch in token[:-2]):
            continue
        ents.append(token)
    seen: set[str] = set()
    out: list[str] = []
    for e in ents:
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out
