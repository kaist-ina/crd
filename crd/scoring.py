"""Step-score aggregation and domain verification penalty (C2, paper Sec. 2.2)."""
from __future__ import annotations


def trimmed_mean(scores, trim: float = 0.25) -> float | None:
    """Drop floor(trim*n) lowest and highest scores and average the rest.

    With 2 judges x 2 samples = 4 scores and trim=0.25 this drops the min and the max and averages the
    middle two, as in the paper. Missing scores (None) are ignored.
    """
    xs = sorted(s for s in scores if s is not None)
    if not xs:
        return None
    k = int(len(xs) * trim)
    core = xs[k:len(xs) - k] or xs
    return sum(core) / len(core)


def divergence_index(step_scores: list, threshold: float) -> int | None:
    """First step scored below threshold; if none, the lowest-scored step (ASSUMED rule)."""
    valid = [(i, s) for i, s in enumerate(step_scores) if s is not None]
    if not valid:
        return None
    for i, s in valid:
        if s < threshold:
            return i
    return min(valid, key=lambda x: x[1])[0]


def apply_divergence_penalty(step_scores: list, correct, threshold: float = 6.0, penalty: float = 0.5):
    """If verification says the chain is wrong, multiply the scores of all steps after the divergence
    point by `penalty`. Returns (new_scores, divergence_index or None)."""
    if correct is not False or not step_scores:
        return list(step_scores), None
    d = divergence_index(step_scores, threshold)
    if d is None:
        return list(step_scores), None
    out = [s if (s is None or i <= d) else s * penalty for i, s in enumerate(step_scores)]
    return out, d


def normalize(score, lo: float = 0.0, hi: float = 10.0) -> float:
    """Map a 0-10 judge score to [0, 1]; a missing score counts as 0."""
    if score is None:
        return 0.0
    return min(1.0, max(0.0, (score - lo) / (hi - lo)))
