"""Backend registry."""
from __future__ import annotations

from pathlib import Path

from .base import LLM, CachedLLM, with_retries
from .embed import build_embedder, cosine


def build_llm(spec: dict, role: str, cache_dir: Path | None = None) -> LLM:
    """spec is one entry of cfg["teachers"] or cfg["judging"]["judges"]; role is "teacher" or "judge"."""
    spec = dict(spec)
    kind = spec.pop("backend")
    if kind == "mock":
        from .mock import MockJudge, MockTeacher
        llm = MockTeacher(**spec) if role == "teacher" else MockJudge(**spec)
    elif kind == "openai_compat":
        from .openai_compat import OpenAICompat
        llm = OpenAICompat(**spec)
    elif kind == "gemini":
        from .gemini import Gemini
        llm = Gemini(**spec)
    else:
        raise ValueError(f"unknown backend {kind!r}")
    if cache_dir is not None and kind != "mock":
        llm = CachedLLM(llm, Path(cache_dir) / f"{role}_{llm.name}.jsonl")
    return llm


__all__ = ["LLM", "CachedLLM", "build_llm", "build_embedder", "cosine", "with_retries"]
