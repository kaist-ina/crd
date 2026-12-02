"""Sentence embedders for step alignment and transition coherence (paper Sec. 2.3)."""
from __future__ import annotations

import hashlib
import math
import re

_WORD = re.compile(r"\w+")


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


class HashingEmbedder:
    """Bag-of-words hashing vectors (stdlib only). For tests and smoke runs, not for real data."""

    def __init__(self, dim: int = 512, **_):
        self.dim = dim

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in _WORD.findall(t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest()[:8], 16)
                v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
            out.append(v)
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", device: str | None = None,
                 batch_size: int = 64, **_):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'crd[embed]' (needs sentence-transformers)") from e
        self.model = SentenceTransformer(model, device=device)
        self.batch_size = batch_size

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False)
        return [v.tolist() for v in vecs]


def build_embedder(cfg: dict):
    kind = cfg.get("backend", "hashing")
    if kind == "hashing":
        return HashingEmbedder(**cfg)
    if kind == "sentence_transformers":
        return SentenceTransformerEmbedder(**{k: v for k, v in cfg.items() if k != "backend"})
    raise ValueError(f"unknown embedder backend {kind!r}")
