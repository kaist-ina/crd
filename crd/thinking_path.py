"""Coherence-aware step stitching, "Thinking Path" (C3, paper Sec. 2.3 and App. C).

Score(u -> v) = lam * V(v) + (1 - lam) * log(eps + C(u, v)),  C(u, v) = (1 + cos(e_u, e_v)) / 2,
maximized over paths with Viterbi DP. The DP follows the App. C pseudocode line by line: step 0 is
initialized with V(s_0) only, the path ends at the last position, and steps scored below tau are
dropped when the path is read back.

Configurable alignment defaults:
- reference chain for alignment = the chain with the median number of reasoning steps;
- a chain's consecutive steps (up to `lookahead`) are merged into one node when the merge matches the
  reference step better than a single step; a merged node takes the mean (or min) of the scores;
- a node whose similarity to the reference position is below `sim_threshold` is a parallel branch:
  the path may continue it within its own chain but may not switch chains into or out of it;
- each chain's final-answer step stays a separate node, is never merged, and ends the chain.
"""
from __future__ import annotations

import math

from .backends.embed import cosine
from .scoring import normalize


def _node(steps: list[dict], chain: int, src: list[int], aligned: bool, merged_score: str) -> dict:
    scores = [s.get("score") for s in steps]
    valid = [s for s in scores if s is not None]
    if not valid:
        score = None
    elif merged_score == "min":
        score = min(valid)
    else:
        score = sum(valid) / len(valid)
    return {
        "text": "\n\n".join(s["text"] for s in steps),
        "score": score,
        "chain": chain,
        "src": src,
        "aligned": aligned,
        "is_answer": any(s.get("is_answer") for s in steps),
    }


def align_steps(chains: list[list[dict]], embed_many, sim_threshold: float = 0.5, lookahead: int = 2,
                merged_score: str = "mean") -> list[list[dict]]:
    """chains[i] = list of {"text", "score", "is_answer"}. Returns node lists with an "emb" per node."""
    reasoning = [[s for s in c if not s.get("is_answer")] for c in chains]
    answers = [[s for s in c if s.get("is_answer")] for c in chains]
    nonempty = [i for i, c in enumerate(reasoning) if c]
    if not nonempty:
        return [[] for _ in chains]
    by_len = sorted(nonempty, key=lambda i: (len(reasoning[i]), i))
    ref = by_len[(len(by_len) - 1) // 2]

    cache: dict[str, list[float]] = {}

    def emb(texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            for t, v in zip(missing, embed_many(missing)):
                cache[t] = v
        return [cache[t] for t in texts]

    ref_emb = emb([s["text"] for s in reasoning[ref]])
    out: list[list[dict]] = []
    for ci, steps in enumerate(reasoning):
        nodes: list[dict] = []
        if ci == ref:
            nodes = [_node([s], ci, [k], True, merged_score) for k, s in enumerate(steps)]
        else:
            j = t = 0
            while j < len(steps):
                if t < len(ref_emb):
                    best_m, best_sim = 1, -2.0
                    for m in range(1, lookahead + 1):
                        if j + m > len(steps):
                            break
                        merged = "\n\n".join(s["text"] for s in steps[j:j + m])
                        sim = cosine(ref_emb[t], emb([merged])[0])
                        if sim > best_sim + 1e-12:
                            best_m, best_sim = m, sim
                    nodes.append(_node(steps[j:j + best_m], ci, list(range(j, j + best_m)),
                                       best_sim >= sim_threshold, merged_score))
                    j += best_m
                    t += 1
                else:  # past the end of the reference: unaligned tail
                    nodes.append(_node([steps[j]], ci, [j], False, merged_score))
                    j += 1
        offset = len(steps)
        for k, a in enumerate(answers[ci][:1]):
            nodes.append(_node([a], ci, [offset + k], True, merged_score))
        out.append(nodes)

    texts = [n["text"] for c in out for n in c]
    vecs = emb(texts)
    k = 0
    for c in out:
        for n in c:
            n["emb"] = vecs[k]
            k += 1
    return out


def transition_coherence(u: dict, v: dict) -> float:
    """C(u, v): cosine similarity of the two step embeddings rescaled from [-1, 1] to [0, 1]."""
    return (1.0 + cosine(u["emb"], v["emb"])) / 2.0


def _allowed(u: dict, v: dict) -> bool:
    if u["is_answer"]:
        return False  # a final-answer step ends its chain
    if u["chain"] == v["chain"]:
        return True
    return u["aligned"] and v["aligned"]


def viterbi(nodes: list[list[dict]], lam: float = 0.7, eps: float = 1e-9, end_anywhere: bool = False):
    """Returns (path, best_score); path is a list of nodes in order (before the tau filter)."""
    chains = [c for c in nodes]
    n = len(chains)
    T = max((len(c) for c in chains), default=0)
    if T == 0:
        return [], float("-inf")
    NEG = float("-inf")
    dp = [[NEG] * n for _ in range(T)]
    parent = [[-1] * n for _ in range(T)]
    for i in range(n):
        if chains[i]:
            dp[0][i] = normalize(chains[i][0]["score"])
    for t in range(1, T):
        for b in range(n):
            if t >= len(chains[b]):
                continue
            v = chains[b][t]
            q = normalize(v["score"])
            best, arg = NEG, -1
            for a in range(n):
                if t - 1 >= len(chains[a]) or dp[t - 1][a] == NEG:
                    continue
                u = chains[a][t - 1]
                if not _allowed(u, v):
                    continue
                val = dp[t - 1][a] + lam * q + (1 - lam) * math.log(transition_coherence(u, v) + eps)
                if val > best:
                    best, arg = val, a
            dp[t][b], parent[t][b] = best, arg

    if end_anywhere:
        ends = [(len(c) - 1, i) for i, c in enumerate(chains) if c and dp[len(c) - 1][i] > NEG]
    else:
        ends = [(T - 1, i) for i in range(n) if T - 1 < len(chains[i]) and dp[T - 1][i] > NEG]
    if not ends:
        return [], NEG
    t, cur = max(ends, key=lambda e: dp[e[0]][e[1]])
    best_score = dp[t][cur]
    path = []
    while t >= 0 and cur >= 0:
        path.append(chains[cur][t])
        cur = parent[t][cur]
        t -= 1
    return path[::-1], best_score


def thinking_path(chains: list[list[dict]], embed_many, lam: float = 0.7, tau: float = 7.0,
                  eps: float = 1e-9, sim_threshold: float = 0.5, lookahead: int = 2,
                  merged_score: str = "mean", end_anywhere: bool = False) -> dict:
    """Full C3 for one problem. Returns {"path": [...], "kept": [...], "score": float}."""
    nodes = align_steps(chains, embed_many, sim_threshold, lookahead, merged_score)
    path, best = viterbi(nodes, lam, eps, end_anywhere)
    kept = [p for p in path if p["score"] is not None and p["score"] >= tau]
    strip = lambda p: {k: v for k, v in p.items() if k != "emb"}  # noqa: E731
    return {"path": [strip(p) for p in path], "kept": [strip(p) for p in kept], "score": best}
