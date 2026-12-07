from __future__ import annotations

from .registry import get_model_spec, list_model_names
from .parsing import parse_correct_answers, MALWARE_JSON_SCHEMA

__all__ = [
    "get_model_spec",
    "list_model_names",
    "parse_correct_answers",
    "MALWARE_JSON_SCHEMA",
    "load_model",
    "generate",
]


# Lazy: inference imports torch/transformers
def load_model(model_name: str, device: str | None = None):
    from .inference import load_model as _load
    return _load(model_name, device)


def generate(model_name: str, prompt: str, **kwargs):
    from .inference import generate as _gen
    return _gen(model_name, prompt, **kwargs)
