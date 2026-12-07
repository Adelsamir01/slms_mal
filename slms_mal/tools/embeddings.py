"""Sentence embeddings for the evidence miner (tau) and the grounding constraint (S(c, e)).

Default: sentence-transformers/all-MiniLM-L6-v2 at a pinned revision (config: evidence.*).
Tests inject a fake embedder with `set_embedder`, so nothing is downloaded in unit tests.
"""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from ..config_loader import cfg


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:  # (n, d), L2-normalised rows
        ...


class MiniLMEmbedder:
    def __init__(self, name: str | None = None, revision: str | None = None, max_seq_length: int | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = name or cfg("evidence.embedder", "sentence-transformers/all-MiniLM-L6-v2")
        self.revision = revision or cfg("evidence.embedder_revision")
        self.model = SentenceTransformer(self.name, revision=self.revision, device="cpu")
        self.model.max_seq_length = int(max_seq_length or cfg("evidence.embedder_max_seq_length", 256))

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        return np.asarray(self.model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                            show_progress_bar=False), dtype=np.float32)


_EMBEDDER: Embedder | None = None


def get_embedder() -> Embedder:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = MiniLMEmbedder()
    return _EMBEDDER


def set_embedder(embedder: Embedder | None) -> None:
    """Override (tests) or reset (None) the process-wide embedder."""
    global _EMBEDDER
    _EMBEDDER = embedder


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of L2-normalised rows."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0] if b.ndim == 2 else 0), dtype=np.float32)
    return a @ b.T
