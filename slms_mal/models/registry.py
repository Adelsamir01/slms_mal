"""Model registry: short name -> spec (hf_id/revision/quant or API provider)."""
from __future__ import annotations

from typing import Any

from ..config_loader import get_models_config

_SECTIONS = ("slms", "cyber", "llms")


def _flatten_models() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    cfg = get_models_config()
    defaults = cfg.get("defaults") or {}
    out: dict[str, dict[str, Any]] = {}
    aliases: dict[str, str] = {}
    for section in _SECTIONS:
        for name, spec in (cfg.get(section) or {}).items():
            merged = dict(spec)
            if section != "llms":
                for k, v in defaults.items():
                    merged.setdefault(k, v)
                merged.setdefault("provider", "hf")
            merged["name"] = name
            out[name] = merged
            for a in merged.get("aliases", []) or []:
                aliases[a] = name
    return out, aliases


_REGISTRY: tuple[dict[str, dict[str, Any]], dict[str, str]] | None = None


def _registry() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _flatten_models()
    return _REGISTRY


def resolve_name(name: str) -> str:
    models, aliases = _registry()
    if name in models:
        return name
    if name in aliases:
        return aliases[name]
    raise KeyError(f"Unknown model: {name}. Available: {list(models)}")


def get_model_spec(name: str) -> dict[str, Any]:
    """Return a copy of the spec for a model short name (or alias)."""
    models, _ = _registry()
    return dict(models[resolve_name(name)])


def list_model_names(model_type: str | None = None) -> list[str]:
    """List registered model names, optionally filtered by type (slm, cyber, llm)."""
    models, _ = _registry()
    if model_type is None:
        return list(models)
    return [k for k, v in models.items() if v.get("type") == model_type]
