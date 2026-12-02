"""RQO preference data (C4) and the token-budget penalty (C5), paper Sec. 2.4 & Rebuttal W4. Pure Python.

v_R = sum_t V_t                                      (trajectory quality from normalized step scores V_t in [0, 1])
R_budget(l) = R_base * exp(-alpha * max(0, l - B))   (applied per budget stage: 32K -> 10K -> 1K, alpha = 1e-3)
w(dv) = clip((exp(beta * dv) - 1) / Z, max=1 + eps)  (beta = 0.1, eps = 0.2, Z = mini-batch EMA mean)
"""
from __future__ import annotations

import math

from .scoring import normalize


def chain_quality(step_scores: list, mode: str = "sum") -> float:
    vals = [normalize(s) for s in step_scores]
    if not vals:
        return 0.0
    return sum(vals) if mode == "sum" else sum(vals) / len(vals)


def budget_penalty(v: float, length: int, budget: int, alpha: float = 1e-3) -> float:
    return v * math.exp(-alpha * max(0, length - budget))


def build_pairs(cands: list[dict], strategy: str = "best_vs_rest", max_pairs: int = 2,
                min_margin: float = 0.5) -> list[tuple[dict, dict, float]]:
    """cands: [{"id", "v", "is_stitched", ...}] for one problem. Returns [(win, lose, dv)], largest dv first.

    Filters pairs to satisfy dv = v_win - v_lose >= min_margin (0.5 by default, per Rebuttal W4).
    best_vs_rest     winner = highest v; losers = the rest
    stitched_vs_rest winner = the stitched trajectory (no pairs if it is not the highest)
    all_ordered      every ordered pair with dv >= min_margin
    """
    if len(cands) < 2:
        return []
    pairs: list[tuple[dict, dict, float]] = []

    def _keep(dv: float) -> bool:
        return dv > 0.0 and dv >= min_margin - 1e-12

    if strategy in ("best_vs_rest", "stitched_vs_rest"):
        if strategy == "stitched_vs_rest":
            wins = [c for c in cands if c.get("is_stitched")]
            if not wins:
                return []
            win = wins[0]
        else:
            win = max(cands, key=lambda c: (c["v"], c.get("is_stitched", False)))
        for c in cands:
            if c is not win and _keep(win["v"] - c["v"]):
                pairs.append((win, c, win["v"] - c["v"]))
    elif strategy == "all_ordered":
        for a in cands:
            for b in cands:
                if a is not b and _keep(a["v"] - b["v"]):
                    pairs.append((a, b, a["v"] - b["v"]))
    else:
        raise ValueError(f"unknown pair strategy {strategy!r}")
    pairs.sort(key=lambda p: -p[2])
    return pairs[:max_pairs] if max_pairs else pairs


def pair_weights(deltas: list[float], beta: float = 0.1, z_norm: str = "mean",
                 w_max: float | None = 1.2) -> list[float]:
    """Offline pair weights w(dv) = clip((exp(beta * dv) - 1) / Z, max=w_max)."""
    raw = [math.expm1(min(beta * max(0.0, d), 50.0)) for d in deltas]
    if not raw:
        return []
    if z_norm == "mean":
        z = sum(raw) / len(raw)
    elif z_norm == "none":
        z = 1.0
    else:
        raise ValueError(f"unknown z_norm {z_norm!r}")
    z = z if z > 0 else 1.0
    w = [r / z for r in raw]
    return [min(x, w_max) for x in w] if w_max is not None else w


class EMAZNormalizer:
    """Mini-batch EMA normalizer for RQO weights (Rebuttal W4):
        raw_i = exp(beta * dv_i) - 1
        Z_ema = decay * Z_ema + (1 - decay) * mean(raw)
        w_i   = min(raw_i / Z_ema, 1 + eps_clip)
    """

    def __init__(self, beta: float = 0.1, ema_decay: float = 0.99, eps_clip: float = 0.2, eps: float = 1e-8):
        self.beta = beta
        self.ema_decay = ema_decay
        self.w_max = 1.0 + eps_clip
        self.eps = eps
        self.z_ema: float | None = None

    def compute_weights(self, deltas: list[float]) -> list[float]:
        if not deltas:
            return []
        raw = [math.expm1(min(self.beta * max(0.0, d), 50.0)) for d in deltas]
        batch_mean = sum(raw) / len(raw)
        if batch_mean > 0:
            if self.z_ema is None:
                self.z_ema = batch_mean
            else:
                self.z_ema = self.ema_decay * self.z_ema + (1.0 - self.ema_decay) * batch_mean
        denom = max(self.z_ema or batch_mean, self.eps)
        return [min(r / denom, self.w_max) for r in raw]
