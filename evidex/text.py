"""Text normalisation and tokenisers.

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
