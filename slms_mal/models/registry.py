"""Model registry: short_name -> hf_id or api spec."""
from typing import Any

from ..config_loader import get_models_config

def _flatten_models() -> dict[str, dict[str, Any]]:
    cfg = get_models_config()
    out: dict[str, dict[str, Any]] = {}
    for section in ("slms", "cyber", "llms"):
        for name, spec in (cfg.get(section) or {}).items():
            out[name] = dict(spec)
    return out

_REGISTRY: dict[str, dict[str, Any]] | None = None

def _registry() -> dict[str, dict[str, Any]]:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _flatten_models()
    return _REGISTRY

def get_model_spec(name: str) -> dict[str, Any]:
    """Return spec dict for model short name (hf_id, params, type)."""
    r = _registry()
    if name not in r:
        raise KeyError(f"Unknown model: {name}. Available: {list(r.keys())}")
    return r[name].copy()

def list_model_names(model_type: str | None = None) -> list[str]:
    """List registered model names, optionally filter by type (slm, cyber, llm)."""
    r = _registry()
    if model_type is None:
        return list(r.keys())
    return [k for k, v in r.items() if v.get("type") == model_type]
