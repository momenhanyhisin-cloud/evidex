"""Inter-annotator agreement (Cohen's kappa), implemented directly.

kappa = (po - pe) / (1 - pe), where po is observed agreement and pe is the
agreement expected from the two marginal label distributions. Written out
because the whole point of W5 is that this number must be checkable by hand.
"""


def cohen_kappa(y1, y2, labels=None) -> dict:
    if len(y1) != len(y2):
        raise ValueError("label sequences must have the same length")
    n = len(y1)
    if n == 0:
        raise ValueError("no labels to compare")
    if labels is None:
        labels = sorted(set(y1) | set(y2))

    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1 = {lab: sum(1 for a in y1 if a == lab) for lab in labels}
    c2 = {lab: sum(1 for b in y2 if b == lab) for lab in labels}
    pe = sum(c1[lab] * c2[lab] for lab in labels) / (n * n)

    if pe == 1.0:
        kappa = 1.0 if po == 1.0 else 0.0
    else:
        kappa = (po - pe) / (1 - pe)

    per_label = {}
    for lab in labels:
        both = sum(1 for a, b in zip(y1, y2) if a == lab and b == lab)
        either = sum(1 for a, b in zip(y1, y2) if a == lab or b == lab)
        per_label[lab] = {"both": both, "either": either,
                          "agreement": round(both / either, 4) if either else None}

    return {"n": n, "po": round(po, 6), "pe": round(pe, 6), "kappa": round(kappa, 6),
            "per_label": per_label}


def interpretation(kappa: float) -> str:
    """Landis & Koch bands, used only as a reading aid, not as a verdict."""
    if kappa >= 0.80:
        return "almost perfect"
    if kappa >= 0.60:
        return "substantial"
    if kappa >= 0.40:
        return "moderate"
    if kappa >= 0.20:
        return "fair"
    return "slight"


def disagreements(y1, y2, ids) -> list[dict]:
    """Rows where the two passes differ, in input order."""
    return [{"id": i, "pass1": a, "pass2": b} for i, a, b in zip(ids, y1, y2) if a != b]
