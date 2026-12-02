"""Gemini backend (google-genai SDK). Needs `pip install google-genai`.

Note: with include_thoughts=True the API returns thought *summaries*, not the raw thinking tokens.
The pipeline uses the visible <think>/<answer> text (cross_feedback.chain_source: content), and stores
the summaries only as `hidden_reasoning`.
"""
from __future__ import annotations

import os

from .base import LLM


class Gemini(LLM):
    def __init__(self, name: str, model: str, api_key_env: str = "GEMINI_API_KEY",
                 temperature: float | None = None, top_p: float | None = None, max_tokens: int | None = None,
                 thinking_budget: int | None = None, include_thoughts: bool = True, **_):
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'crd[api]' (needs the google-genai package)") from e
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"environment variable {api_key_env} is not set (teacher {name})")
        self.name, self.model, self._types = name, model, types
        self.client = genai.Client(api_key=key)
        self.default_temperature, self.default_top_p, self.default_max_tokens = temperature, top_p, max_tokens
        self.thinking_budget, self.include_thoughts = thinking_budget, include_thoughts

    def generate(self, messages, *, temperature=None, max_tokens=None, seed=None):
        types = self._types
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
        contents = [
            types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=m["content"])])
            for m in messages if m["role"] != "system"
        ]
        tk = {"include_thoughts": self.include_thoughts}
        if self.thinking_budget is not None:
            tk["thinking_budget"] = self.thinking_budget
        thinking = types.ThinkingConfig(**tk)
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.default_temperature if temperature is None else temperature,
            top_p=self.default_top_p,
            max_output_tokens=self.default_max_tokens if max_tokens is None else max_tokens,
            seed=seed,
            thinking_config=thinking,
        )
        resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
        thoughts, text = [], []
        cand = resp.candidates[0] if resp.candidates else None
        for part in (cand.content.parts if cand and cand.content and cand.content.parts else []):
            if part.text:
                (thoughts if getattr(part, "thought", False) else text).append(part.text)
        um = resp.usage_metadata
        usage = {
            "prompt_tokens": getattr(um, "prompt_token_count", None),
            "completion_tokens": getattr(um, "candidates_token_count", None),
            "thoughts_tokens": getattr(um, "thoughts_token_count", None),
        } if um else {}
        return {
            "text": "".join(text),
            "reasoning": "".join(thoughts) or None,
            "usage": usage,
            "finish_reason": str(getattr(cand, "finish_reason", "")) if cand else None,
        }
