"""OpenAI-compatible chat backend: DeepSeek API (deepseek-reasoner), vLLM servers for the judges,
OpenRouter, etc. Needs `pip install openai`."""
from __future__ import annotations

import os

from .base import LLM


class OpenAICompat(LLM):
    def __init__(self, name: str, model: str, base_url: str | None = None, api_key_env: str | None = None,
                 temperature: float | None = None, top_p: float | None = None, max_tokens: int | None = None,
                 timeout: float = 1800, **_):
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'crd[api]' (needs the openai package)") from e
        key = os.environ.get(api_key_env) if api_key_env else None
        if api_key_env and not key:
            raise RuntimeError(f"environment variable {api_key_env} is not set (teacher/judge {name})")
        self.name, self.model = name, model
        self.default_temperature, self.default_top_p, self.default_max_tokens = temperature, top_p, max_tokens
        self.client = OpenAI(api_key=key or "EMPTY", base_url=base_url, timeout=timeout, max_retries=0)

    def generate(self, messages, *, temperature=None, max_tokens=None, seed=None):
        kwargs = {"model": self.model, "messages": messages}
        t = self.default_temperature if temperature is None else temperature
        m = self.default_max_tokens if max_tokens is None else max_tokens
        if t is not None:
            kwargs["temperature"] = t
        if self.default_top_p is not None:
            kwargs["top_p"] = self.default_top_p
        if m is not None:
            kwargs["max_tokens"] = m
        if seed is not None:
            kwargs["seed"] = seed
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        usage = resp.usage.model_dump() if getattr(resp, "usage", None) else {}
        return {
            "text": msg.content or "",
            "reasoning": getattr(msg, "reasoning_content", None),  # DeepSeek-R1 hidden reasoning
            "usage": usage,
            "finish_reason": resp.choices[0].finish_reason,
        }
