"""Quick test: all model hf_id entries resolve to existing Hugging Face repos."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import requests

from slms_mal.models.registry import _flatten_models
from conftest import network


@network
def test_all_hf_links_exist() -> None:
    """Each model with hf_id has a reachable Hugging Face repo (HTTP 200)."""
    models, _ = _flatten_models()
    base = "https://huggingface.co/"
    session = requests.Session()
    session.headers.update({"User-Agent": "slms_mal-test/1.0"})
    missing = []
    for name, spec in models.items():
        hf_id = spec.get("hf_id")
        if not hf_id or "/" not in hf_id:
            continue
        url = base + hf_id
        try:
            r = session.head(url, timeout=10, allow_redirects=True)
            if r.status_code != 200:
                missing.append((name, hf_id, r.status_code))
        except Exception as e:
            missing.append((name, hf_id, str(e)))
    assert not missing, (
        "Some Hugging Face model links failed: "
        + ", ".join(f"{n} ({hf}): {s}" for n, hf, s in missing)
    )
