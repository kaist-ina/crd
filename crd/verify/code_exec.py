"""Run a candidate program against test cases in a subprocess with time and memory limits.

This executes model-written code. Run the verify stage inside a container or a throwaway VM user.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

_FN_HARNESS = """
import json, sys
_args = json.loads(sys.stdin.read())
_fn = globals().get({fn!r})
if _fn is None and 'Solution' in globals():
    _fn = getattr(Solution(), {fn!r})
_res = _fn(*_args) if isinstance(_args, list) else _fn(_args)
print(json.dumps(_res))
"""


def _limits(timeout_s: float, mem_bytes: int):
    def apply():  # runs in the child before exec (POSIX only)
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (int(timeout_s) + 1, int(timeout_s) + 1))
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except Exception:
            pass
    return apply if os.name == "posix" else None


def _norm_out(s: str) -> list[str]:
    return [" ".join(line.split()) for line in s.strip().splitlines() if line.strip()]


def _same_json(got: str, expected) -> bool:
    try:
        val = json.loads(got.strip().splitlines()[-1])
    except Exception:
        return False
    if val == expected:
        return True
    return isinstance(expected, list) and len(expected) == 1 and val == expected[0]


def run_tests(code: str, tests: dict, timeout_s: float = 5.0, max_tests: int = 20,
              mem_bytes: int = 2 * 1024 ** 3) -> dict:
    """tests = {"inputs": [...], "outputs": [...], "fn_name": optional}. Returns pass counts."""
    inputs = list(tests.get("inputs") or [])[:max_tests]
    outputs = list(tests.get("outputs") or [])[:max_tests]
    fn = tests.get("fn_name")
    if not inputs:
        return {"passed": 0, "total": 0, "all_passed": None, "error": "no tests"}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "solution.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code + ("\n" + _FN_HARNESS.format(fn=fn) if fn else "\n"))
        passed, first_error = 0, None
        for inp, exp in zip(inputs, outputs):
            stdin = json.dumps(inp) if fn else ("\n".join(inp) if isinstance(inp, list) else str(inp))
            try:
                r = subprocess.run([sys.executable, "-I", path], input=stdin, capture_output=True, text=True,
                                   timeout=timeout_s, cwd=d, preexec_fn=_limits(timeout_s, mem_bytes))
            except subprocess.TimeoutExpired:
                first_error = first_error or "timeout"
                continue
            if r.returncode != 0:
                first_error = first_error or (r.stderr.strip().splitlines() or ["runtime error"])[-1][:200]
                continue
            ok = _same_json(r.stdout, exp) if fn else _norm_out(r.stdout) == _norm_out(
                "\n".join(exp) if isinstance(exp, list) else str(exp))
            passed += ok
    total = len(inputs)
    return {"passed": passed, "total": total, "all_passed": passed == total, "error": first_error}
