"""Domain-specific verification (paper Sec. 2.2, last paragraph).

math/stem: answer equivalence with the ground truth (math-verify if installed, else normalized match).
code:      execute against the problem's tests.
logic:     reasoning-gym scorer if installed, else normalized match.
Returns correct=None when the problem has no usable ground truth.
"""
from __future__ import annotations

import re
from fractions import Fraction

from ..parsing import extract_code, extract_final_answer
from .code_exec import run_tests

_STRIP = re.compile(r"\\left|\\right|\\!|\\,|\\;|\\:|\$|\\text\{([^}]*)\}|\\mathrm\{([^}]*)\}")


def _norm(s: str) -> str:
    s = _STRIP.sub(lambda m: m.group(1) or m.group(2) or "", s or "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\s+", "", s).rstrip(".").lower()
    return s


def _as_number(s: str):
    s = _norm(s).replace(",", "")
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        return Fraction(int(m.group(1)), int(m.group(2)))
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def math_equal(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        from math_verify import parse, verify
        g, p = gold.strip().strip("$"), pred.strip().strip("$")
        try:
            return bool(verify(parse(f"${g}$", parsing_timeout=None), parse(f"${p}$", parsing_timeout=None),
                               timeout_seconds=None))
        except TypeError:  # older math-verify without the timeout arguments
            return bool(verify(parse(f"${g}$"), parse(f"${p}$")))
    except ImportError:
        pass
    except Exception:
        pass
    if _norm(pred) == _norm(gold):
        return True
    a, b = _as_number(pred), _as_number(gold)
    return a is not None and b is not None and a == b


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def logic_equal(pred: str | None, problem: dict) -> bool:
    if pred is None:
        return False
    meta = problem.get("meta") or {}
    task, entry = meta.get("rg_task"), meta.get("rg_entry")
    if task and entry:
        try:
            import reasoning_gym
            return float(reasoning_gym.get_score_answer_fn(task)(pred, entry)) >= 0.999
        except ImportError:
            pass
    return _norm_text(pred) == _norm_text(problem.get("answer"))


def check_chain(problem: dict, chain: dict, code_timeout_s: float = 5.0) -> dict:
    """chain has "think" and "answer". Returns {"correct": bool|None, "pred": ..., "detail": ...}."""
    domain = problem["domain"]
    if domain == "code":
        code = extract_code(chain.get("answer")) or extract_code(chain.get("think"))
        if not problem.get("tests"):
            return {"correct": None, "pred": None, "detail": "no tests"}
        if not code:
            return {"correct": False, "pred": None, "detail": "no code block"}
        res = run_tests(code, problem["tests"], timeout_s=code_timeout_s)
        return {"correct": res["all_passed"], "pred": None, "detail": res}
    pred = extract_final_answer(chain.get("answer"), chain.get("think", ""))
    if problem.get("answer") is None and not (problem.get("meta") or {}).get("rg_entry"):
        return {"correct": None, "pred": pred, "detail": "no ground truth"}
    if domain == "logic":
        return {"correct": logic_equal(pred, problem), "pred": pred, "detail": None}
    return {"correct": math_equal(pred, problem["answer"]), "pred": pred, "detail": None}
