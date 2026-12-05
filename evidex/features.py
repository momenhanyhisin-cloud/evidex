"""The twelve interpretable features.

Design rule (anti-leakage): every function reads only the claim text, the
candidate sentence and an optional *numeric/structural* context. None of them
may read the perturbation metadata used to build the synthetic set. The call
signature enforces this, and a test pins it.

Each feature returns a plain int/float so a reader can recompute it by hand.
No embedding, no model, no tokenizer.
"""

from __future__ import annotations

from . import text as T

FEATURE_NAMES = [
    "num_match",
    "num_conflict",
    "neg_diff",
    "quant_diff",
    "entity_overlap",
    "entity_conflict",
    "causal_diff",
    "modal_diff",
    "para_distance",
    "len_norm",
    "bm25_norm",
    "time_conflict",
]


def num_match(claim: str, sent: str, ctx: dict | None = None) -> float:
    """Jaccard overlap of numeric values. 0.0 when neither side has numbers."""
    a = set(T.extract_numbers(claim))
    b = set(T.extract_numbers(sent))
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def num_conflict(claim: str, sent: str, ctx: dict | None = None) -> float:
    """1.0 when both sides carry numbers and the value sets share nothing.

    Deliberately order-free and conservative. A positional comparison would
    call a reordered list a conflict; this one does not. Partial disagreement is
    not a conflict here either — it lowers `num_match`, and a claim that keeps
    one correct number while changing another is handled by `num_match` dropping
    rather than by a hard flag firing.
    """
    a = set(T.extract_numbers(claim))
    b = set(T.extract_numbers(sent))
    if not a or not b:
        return 0.0
    return 0.0 if (a & b) else 1.0


def neg_diff(claim: str, sent: str, ctx: dict | None = None) -> int:
    """Negation-cue count difference: claim minus sentence.

    Lexicalised 不-words (不同, 不断, 不仅 …) are not counted; counting them was
    producing contradiction signals on sentences that contain no negation.
    """
    return T.count_negations(claim) - T.count_negations(sent)


def quant_diff(claim: str, sent: str, ctx: dict | None = None) -> int:
    """Quantifier strength difference (0 = some, 1 = most, 2 = all).

    Returns 0 when either side carries no quantifier: absence of a quantifier is
    not evidence of a weaker claim, so it must not produce a fake signal.
    """
    a = T.max_level(claim, T.QUANTIFIERS)
    b = T.max_level(sent, T.QUANTIFIERS)
    if a is None or b is None:
        return 0
    return a - b


def entity_overlap(claim: str, sent: str, ctx: dict | None = None) -> float:
    """Share of claim entities that also appear in the sentence."""
    ents = T.extract_entities(claim)
    if not ents:
        return 0.0
    s = T.normalize(sent)
    hit = sum(1 for e in ents if e in s)
    return hit / len(ents)


def entity_conflict(claim: str, sent: str, ctx: dict | None = None) -> float:
    """1.0 when no claim entity appears but the sentence introduces its own."""
    ents = T.extract_entities(claim)
    if not ents:
        return 0.0
    s = T.normalize(sent)
    if any(e in s for e in ents):
        return 0.0
    return 1.0 if T.extract_entities(sent) else 0.0


def causal_diff(claim: str, sent: str, ctx: dict | None = None) -> int:
    """Causal-connective mismatch.

    0 = same presence, 1 = causal only on the claim side, 2 = causal only on the
    sentence side (the classic "parallelism read as causation" error).
    """
    a = T.count_occurrences(claim, T.CAUSAL) > 0
    b = T.count_occurrences(sent, T.CAUSAL) > 0
    if a == b:
        return 0
    return 2 if b else 1


def modal_diff(claim: str, sent: str, ctx: dict | None = None) -> int:
    """Modality strength difference (0 = may, 1 = should, 2 = must). 0 if absent."""
    a = T.max_level(claim, T.MODALS)
    b = T.max_level(sent, T.MODALS)
    if a is None or b is None:
        return 0
    return a - b


def para_distance(claim: str, sent: str, ctx: dict | None = None) -> int:
    """0 same paragraph, 1 same document, 2 different documents.

    Missing structural information returns 1, not 0. The previous version
    returned "same paragraph" when both paragraph numbers were absent, which
    turned absent evidence into the strongest possible proximity signal.
    """
    ctx = ctx or {}
    claim_doc, sent_doc = ctx.get("claim_doc"), ctx.get("sent_doc")
    if claim_doc is None or sent_doc is None:
        return 1
    if claim_doc != sent_doc:
        return 2
    claim_para, sent_para = ctx.get("claim_para"), ctx.get("sent_para")
    if claim_para is None or sent_para is None:
        return 1
    return 0 if claim_para == sent_para else 1


def len_norm(claim: str, sent: str, ctx: dict | None = None) -> float:
    """Sentence length divided by the corpus average sentence length."""
    avg = float((ctx or {}).get("avg_sentence_len") or 20.0)
    if avg <= 0:
        avg = 20.0
    return T.count_chars(sent) / avg


def bm25_norm(claim: str, sent: str, ctx: dict | None = None) -> float:
    """BM25 score normalised by the best candidate score for this claim."""
    ctx = ctx or {}
    raw = float(ctx.get("bm25_raw") or 0.0)
    top = float(ctx.get("bm25_max") or 0.0)
    return raw / top if top > 0 else 0.0


def time_conflict(claim: str, sent: str, ctx: dict | None = None) -> float:
    """1.0 when years disagree or future/past framing is mixed."""
    a = set(T.extract_numbers(claim))
    b = set(T.extract_numbers(sent))
    if a and b and a != b and len(a) == len(b):
        return 1.0
    if T.has_any(claim, T.FUTURE) and T.has_any(sent, T.PAST):
        return 1.0
    if T.has_any(claim, T.PAST) and T.has_any(sent, T.FUTURE):
        return 1.0
    return 0.0


REGISTRY = [
    num_match, num_conflict, neg_diff, quant_diff, entity_overlap,
    entity_conflict, causal_diff, modal_diff, para_distance, len_norm,
    bm25_norm, time_conflict,
]


def extract(claim: str, sent: str, ctx: dict | None = None) -> dict[str, float]:
    """Return the 12-dimensional feature vector, keyed by FEATURE_NAMES."""
    values = [fn(claim, sent, ctx) for fn in REGISTRY]
    if len(values) != len(FEATURE_NAMES):
        raise AssertionError("feature registry and names are out of sync")
    return {name: float(v) for name, v in zip(FEATURE_NAMES, values)}


def as_vector(claim: str, sent: str, ctx: dict | None = None) -> list[float]:
    d = extract(claim, sent, ctx)
    return [d[n] for n in FEATURE_NAMES]


__all__ = ["FEATURE_NAMES", "REGISTRY", "extract", "as_vector"]
