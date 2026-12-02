"""LLM interface, retries and an on-disk response cache."""
from __future__ import annotations

import json
import random
import sys
import threading
import time
from pathlib import Path

from ..io import read_jsonl, stable_hash


class LLM:
    """generate() returns {"text": str, "reasoning": str | None, "usage": dict}."""

    name: str = "llm"
    model: str = ""

    def generate(self, messages: list[dict], *, temperature: float | None = None,
                 max_tokens: int | None = None, seed: int | None = None) -> dict:
        raise NotImplementedError


def with_retries(fn, max_retries: int = 5, base_delay: float = 2.0):
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:  # network errors, rate limits, 5xx
            if attempt == max_retries:
                raise
            delay = base_delay * (2 ** attempt) * (0.5 + random.random())
            print(f"[retry] {type(e).__name__}: {e} -> sleeping {delay:.1f}s", file=sys.stderr)
            time.sleep(delay)


class CachedLLM(LLM):
    """Wraps an LLM; identical requests (same model, messages, params, seed) are answered from disk.

    This keeps a crashed or re-run stage from paying for the same API call twice.
    """

    def __init__(self, inner: LLM, cache_path):
        self.inner, self.name, self.model = inner, inner.name, inner.model
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mem = {}
        if self.path.exists():
            for row in read_jsonl(self.path):
                self._mem[row["key"]] = row["response"]
        self._lock = threading.Lock()

    def generate(self, messages, *, temperature=None, max_tokens=None, seed=None):
        key = stable_hash([self.inner.model, messages, temperature, max_tokens, seed])
        hit = self._mem.get(key)
        if hit is not None:
            return hit
        resp = self.inner.generate(messages, temperature=temperature, max_tokens=max_tokens, seed=seed)
        with self._lock:
            self._mem[key] = resp
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "response": resp}, ensure_ascii=False) + "\n")
        return resp
