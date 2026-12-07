"""Shared fixtures. Unit tests never download models: they use FakeEmbedder and scripted LLMs.
Set SLMS_MAL_SLOW=1 to also run the tests that load MiniLM / Tiny-GPT2, and SLMS_MAL_NETWORK=1 for
tests that query the Hugging Face Hub."""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.paths import get_questions_path  # noqa: E402


class FakeEmbedder:
    """Hashed bag-of-words, L2-normalised: cosine = word overlap. Deterministic, no downloads."""

    dim = 512

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


@pytest.fixture
def fake_embedder():
    from slms_mal.tools import embeddings

    emb = FakeEmbedder()
    embeddings.set_embedder(emb)
    yield emb
    embeddings.set_embedder(None)


requires_data = pytest.mark.skipif(not get_questions_path().exists(),
                                   reason="benchmark data missing: run scripts/ensure_benchmark_data.py")
slow = pytest.mark.skipif(os.environ.get("SLMS_MAL_SLOW") != "1", reason="set SLMS_MAL_SLOW=1")
network = pytest.mark.skipif(os.environ.get("SLMS_MAL_NETWORK") != "1", reason="set SLMS_MAL_NETWORK=1")


class ScriptedLLM:
    """generate_fn stand-in: records every (model, prompt, purpose) and answers from a callable."""

    def __init__(self, respond):
        self.respond = respond
        self.calls = []

    def __call__(self, model, prompt, purpose=None, **kw):
        self.calls.append({"model": model, "prompt": prompt, "purpose": purpose})
        return self.respond(model, prompt, purpose, len(self.calls))
