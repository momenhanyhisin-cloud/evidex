"""Locate the part of a sentence that carries the evidence.

A label alone ("SUPPORT") is not checkable. A reader has to be able to jump to
the words that decided it, and a citation has to point at a span rather than at
a whole paragraph. This module finds that span without any model: it aligns the
claim to the sentence, keeps a window that covers as many claim terms as
possible while staying as short as it can, and reports the terms it could not
find. What it cannot do is decide the label; it only makes the label inspectable.

Two sources of error are reported rather than hidden:

- ``coverage`` is the share of content terms of the claim found inside the
  window. A low value is evidence for INSUFFICIENT, so it is also a usable
  feature, not only a display detail.
- ``gaps`` lists sentence units inside the window that match nothing in the
  claim. A window with many gaps is a window that happens to be wide, and the
  span should not be trusted as "the reason".

Units are matched as written, so the offsets are valid against the original
string, not against a normalised copy. Offsets are half-open, in characters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import normalize

# Latin and digit runs stay one unit. A run written without spaces is cut into
# overlapping character bigrams, each carrying the offsets of its two characters,
# so a span can still be pointed at with a character range. This is the same
# choice the retriever makes (see text.char_bigrams), for the same reason.
_RUN = re.compile(r"[0-9A-Za-z]+|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_HIRA = re.compile(r"^[\u3040-\u309f]+$")

STOPWORDS = frozenset(
    """a an the of in on at to for from by with without and or but if then than that this these those
    is are was were be been being do does did have has had it its as we you they he she i our their his
    her not no can could may might will would should must there here which who whom whose what when where
    why how also such more most less least very much many few some any all both each other into over under
    about across between during before after above below up down out off again further once only own same so
    too s t d ll m re ve""".split()
)


@dataclass(frozen=True)
class Unit:
    text: str
    start: int
    end: int
    key: str


@dataclass
class Span:
    start: int
    end: int
    text: str
    coverage: float
    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    gaps: int = 0

    def as_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "coverage": round(self.coverage, 4),
            "matched": self.matched,
            "missing": self.missing,
            "gaps": self.gaps,
        }


def units(text: str) -> list[Unit]:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    out: list[Unit] = []
    for m in _RUN.finditer(text):
        run = m.group(0)
        if run.isascii():
            out.append(Unit(run, m.start(), m.end(), normalize(run)))
        elif len(run) == 1:
            out.append(Unit(run, m.start(), m.end(), normalize(run)))
        else:
            for i in range(len(run) - 1):
                piece = run[i : i + 2]
                out.append(Unit(piece, m.start() + i, m.start() + i + 2, normalize(piece)))
    return out


def content_keys(text: str) -> list[str]:
    seen: list[str] = []
    for u in units(text):
        # Hiragana-only bigrams are grammatical glue ("\u306e\u5229" is informative,
        # "\u304c\u9032" is not, and "\u3044\u308b" is a copula). Dropping them keeps the
        # coverage number about content.
        if _HIRA.match(u.text) or u.key in STOPWORDS or len(u.key) < 2:
            if not u.key.isdigit():
                continue
        if u.key not in seen:
            seen.append(u.key)
    return seen


def locate(claim: str, sentence: str, min_coverage: float = 0.34) -> Span | None:
    """Smallest window of ``sentence`` that covers the most claim terms.

    Ties are broken towards the shorter window, then the earlier one, so the
    result is deterministic and can be asserted in a test.
    """
    if not isinstance(min_coverage, float) or not 0.0 <= min_coverage <= 1.0:
        raise ValueError("min_coverage must be a float in [0, 1]")
    wanted = content_keys(claim)
    if not wanted:
        return None
    wanted_set = set(wanted)
    sunits = units(sentence)
    if not sunits:
        return None

    hit = [u.key in wanted_set for u in sunits]
    if not any(hit):
        return None

    best: tuple[int, int, int, int] | None = None  # (-covered, length, start, end)
    n = len(sunits)
    for i in range(n):
        if not hit[i]:
            continue
        covered: set[str] = set()
        for j in range(i, n):
            if hit[j]:
                covered.add(sunits[j].key)
            if len(covered) / len(wanted_set) < min_coverage:
                continue
            length = sunits[j].end - sunits[i].start
            cand = (-len(covered), length, sunits[i].start, sunits[j].end)
            if best is None or cand < best:
                best = cand
    if best is None:
        return None

    _, _, start, end = best
    inside = [u for u in sunits if u.start >= start and u.end <= end]
    matched = sorted({u.key for u in inside if u.key in wanted_set})
    return Span(
        start=start,
        end=end,
        text=sentence[start:end],
        coverage=len(matched) / len(wanted_set),
        matched=matched,
        missing=[k for k in wanted if k not in matched],
        gaps=sum(1 for u in inside if u.key not in wanted_set),
    )


def numeric_divergence(claim: str, sentence: str) -> list[tuple[str, str]]:
    """Numbers that appear on one side only, paired by order of appearance.

    "the error fell 30%" against "the error fell 12%" should surface as
    ("30", "12"), which is what a reader needs in order to see why the pair was
    called CONTRADICT. The pairing is positional and can be wrong when the two
    sides mention numbers in a different order; ``features.num_conflict`` already
    treats order as irrelevant, so this helper is for display only.
    """
    left = [u.text for u in units(claim) if u.text.isdigit()]
    right = [u.text for u in units(sentence) if u.text.isdigit()]
    only_r = [x for x in right if x not in left]
    only_l = [x for x in left if x not in right]
    return list(zip(only_l, only_r))


def cite(doc_id: str, sent_id: str, span: Span | None) -> str:
    """A citation string a reader can check: doc, sentence, span."""
    if span is None:
        return f"[{doc_id} {sent_id}] (no span)"
    return f'[{doc_id} {sent_id} chars {span.start}-{span.end}] "{span.text}"'
