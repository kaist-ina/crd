"""Overlap check between training problems and evaluation sets (paper Sec. 3, Contamination Analysis).

A training problem is dropped if it shares any n-gram (default 13 words, ASSUMED) with an evaluation
problem, or if its normalized text equals one (for problems shorter than n words).
"""
from __future__ import annotations

import re

_TOK = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOK.findall((text or "").lower())


def _ngrams(tokens: list[str], n: int) -> set:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


class OverlapIndex:
    def __init__(self, eval_texts: dict[str, list[str]], n: int = 13):
        self.n = n
        self.grams: dict[tuple, str] = {}
        self.exact: dict[str, str] = {}
        for name, texts in eval_texts.items():
            for t in texts:
                toks = _tokens(t)
                self.exact[" ".join(toks)] = name
                for g in _ngrams(toks, n):
                    self.grams.setdefault(g, name)

    def hit(self, text: str) -> str | None:
        """Name of the evaluation set the text overlaps with, or None."""
        toks = _tokens(text)
        name = self.exact.get(" ".join(toks))
        if name:
            return name
        for g in _ngrams(toks, self.n):
            if g in self.grams:
                return self.grams[g]
        return None
