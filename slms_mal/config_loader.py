"""Load YAML configs from config/ (override the directory with SLMS_MAL_CONFIG_DIR)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def config_dir() -> Path:
    env = os.environ.get("SLMS_MAL_CONFIG_DIR")
    return Path(env).resolve() if env else _DEFAULT_CONFIG_DIR


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict[str, Any]:
    path = config_dir() / f"{name}.yaml"
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def get_benchmark_config() -> dict[str, Any]:
    return load_yaml("benchmark")


def get_models_config() -> dict[str, Any]:
    return load_yaml("models")


def get_systems_config() -> dict[str, Any]:
    return load_yaml("systems")


def cfg(path: str, default: Any = None) -> Any:
    """Dotted lookup in systems.yaml, e.g. cfg("evidence.confidence_threshold")."""
    node: Any = get_systems_config()
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
