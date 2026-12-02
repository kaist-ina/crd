"""Split a reasoning chain into steps (the paper does not state its rule; ASSUMED).

auto: use "Step k:" markers when there are at least two, else blank-line paragraphs.
Code fences are never split. Fragments shorter than min_chars join the previous step, and the chain
is merged down to at most max_steps steps. The <answer> part becomes its own final step.
"""
from __future__ import annotations

import re

_STEP_MARK = re.compile(r"(?m)^\s*(?:\*\*)?Step\s+\d+\s*[:.)]")


def _paragraphs(text: str) -> list[str]:
    parts, buf, in_code = [], [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        if not line.strip() and not in_code:
            if buf:
                parts.append("\n".join(buf).strip())
                buf = []
            continue
        buf.append(line)
    if buf:
        parts.append("\n".join(buf).strip())
    return [p for p in parts if p]


def _by_markers(text: str) -> list[str]:
    starts = [m.start() for m in _STEP_MARK.finditer(text)]
    if starts and starts[0] > 0 and text[: starts[0]].strip():
        starts = [0] + starts
    bounds = starts + [len(text)]
    return [text[a:b].strip() for a, b in zip(bounds, bounds[1:]) if text[a:b].strip()]


def _merge_short(parts: list[str], min_chars: int) -> list[str]:
    out: list[str] = []
    for p in parts:
        if out and len(p) < min_chars:
            out[-1] = out[-1] + "\n\n" + p
        else:
            out.append(p)
    if len(out) > 1 and len(out[0]) < min_chars:
        out[1] = out[0] + "\n\n" + out[1]
        out = out[1:]
    return out


def _cap(parts: list[str], max_steps: int) -> list[str]:
    parts = list(parts)
    while len(parts) > max_steps:
        # merge the adjacent pair with the smallest combined length
        i = min(range(len(parts) - 1), key=lambda k: len(parts[k]) + len(parts[k + 1]))
        parts[i : i + 2] = [parts[i] + "\n\n" + parts[i + 1]]
    return parts


def split_steps(think: str, answer: str | None = None, method: str = "auto",
                min_chars: int = 40, max_steps: int = 20) -> list[str]:
    think = (think or "").strip()
    if method == "markers" or (method == "auto" and len(_STEP_MARK.findall(think)) >= 2):
        parts = _by_markers(think)
    else:
        parts = _paragraphs(think)
    parts = _merge_short(parts, min_chars)
    budget = max_steps - (1 if answer else 0)
    parts = _cap(parts, max(1, budget))
    if answer:
        parts.append("Final answer: " + answer.strip())
    return parts


def split_chain_record(chain: dict, cfg_steps: dict) -> list[str]:
    return split_steps(
        chain.get("think", ""),
        chain.get("answer"),
        method=cfg_steps.get("method", "auto"),
        min_chars=cfg_steps.get("min_chars", 40),
        max_steps=cfg_steps.get("max_steps", 20),
    )
