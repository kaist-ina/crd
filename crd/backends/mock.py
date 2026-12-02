"""Deterministic mock teacher and judge for offline smoke tests (no API, no GPU).

The mock teacher solves toy problems of the form "a + b", "a * b", "a - b" (math), a two-number
stdin program (code), or a yes/no syllogism (logic), and makes deliberate mistakes at a fixed rate so
that cross-feedback, verification and stitching have something to fix.
"""
from __future__ import annotations

import hashlib
import re

from .base import LLM

_ARITH = re.compile(r"(-?\d+)\s*([+*\-])\s*(-?\d+)")
_CLAIM = re.compile(r"(-?\d+)\s*([+*\-])\s*(-?\d+)\s*=\s*(-?\d+)")


def _u(*parts) -> float:
    """Deterministic uniform number in [0, 1) from the given parts."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16) / 0x100000000


def _section(text: str, start: str, end: str) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    i += len(start)
    j = text.find(end, i)
    return text[i:j if j >= 0 else None].strip()


def _apply(a: int, op: str, b: int) -> int:
    return a + b if op == "+" else a * b if op == "*" else a - b


class MockTeacher(LLM):
    def __init__(self, name: str, error_rate: float = 0.4, fix_rate: float = 0.8, **_):
        self.name, self.model = name, f"mock-{name}"
        self.error_rate, self.fix_rate = error_rate, fix_rate

    def generate(self, messages, *, temperature=None, max_tokens=None, seed=None):
        user = messages[-1]["content"]
        problem = _section(user, "[PROBLEM]\n", "\n\n[DOMAIN]")
        domain = _section(user, "[DOMAIN]\n", "\n").strip()
        review = "[PEER REASONING CHAIN]" in user
        if review:
            wrong = _u(self.name, problem, "review", user[-200:]) > self.fix_rate
        else:
            wrong = _u(self.name, problem, "init") < self.error_rate
        think, answer = self._solve(problem, domain, wrong)
        text = ""
        if review:
            verdict = "NEEDS_MAJOR_REVISION" if not wrong else "ACCEPT_WITH_MINOR_FIXES"
            text += ("<review>\n- Strengths: the setup is clear.\n- Weaknesses: math:arithmetic "
                     f"- the final computation must be re-checked.\n- Verdict: {verdict}\n</review>\n\n")
        text += f"<think>\n{think}\n</think>\n\n<answer>\n{answer}\n</answer>"
        return {"text": text, "reasoning": None, "usage": {"input_chars": len(user), "output_chars": len(text)}}

    def _solve(self, problem: str, domain: str, wrong: bool):
        if domain == "CODE":
            op = "*" if "product" in problem.lower() else "+"
            expr = f"a {op} b" if not wrong else f"a {op} b + 1"
            code = f"a, b = map(int, input().split())\nprint({expr})"
            think = ("Step 1: The input is one line with two integers a and b separated by a space, so I read "
                     "and split it.\n\nStep 2: The required output is the "
                     f"{'product' if op == '*' else 'sum'} of the two integers, printed on one line.")
            return think, f"```python\n{code}\n```"
        if domain == "LOGIC":
            ans = "no" if wrong else "yes"
            think = ("Step 1: The premises are 'all A are B' and 'all B are C', two universal statements that "
                     "can be chained.\n\nStep 2: By transitivity of universal inclusion, every A is a C, so "
                     f"the claim follows and the answer is {ans}.")
            return think, ans
        m = _ARITH.search(problem)
        if not m:
            return "Step 1: I could not parse the problem into a known toy form.", "\\boxed{unknown}"
        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
        val = _apply(a, op, b) + (1 if wrong else 0)
        think = (f"Step 1: The problem asks for the value of the expression {a} {op} {b}, a single "
                 f"arithmetic operation.\n\nStep 2: Both operands are integers, so the result is an integer "
                 f"and no rounding is needed.\n\nStep 3: Computing directly, {a} {op} {b} = {val}.")
        return think, f"\\boxed{{{val}}}"


class MockJudge(LLM):
    """Scores a step 9-10 if its arithmetic claims hold, 2-4 if any claim is false, else 7-9."""

    def __init__(self, name: str, **_):
        self.name, self.model = name, f"mock-{name}"

    def generate(self, messages, *, temperature=None, max_tokens=None, seed=None):
        user = messages[-1]["content"]
        step = _section(user, "Current Step:", "\n\n[OUTPUT FORMAT]")
        jitter = _u(self.name, step, seed) - 0.5
        claims = _CLAIM.findall(step)
        if claims and any(_apply(int(a), op, int(b)) != int(c) for a, op, b, c in claims):
            score, err = 3.0 + jitter, "Calculation"
        elif claims:
            score, err = 9.3 + jitter, "None"
        elif "b + 1" in step or " is no." in step:
            score, err = 2.5 + jitter, "Logical Leap"
        else:
            score, err = 8.0 + 2 * jitter, "None"
        text = f"Score: {score:.1f}\nError Type: {err}\nRationale: mock judge."
        return {"text": text, "reasoning": None, "usage": {}}
