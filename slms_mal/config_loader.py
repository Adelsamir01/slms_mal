"""Load YAML configs from config/."""
from pathlib import Path
from typing import Any

import yaml

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

def load_yaml(name: str) -> dict[str, Any]:
    path = _CONFIG_DIR / f"{name}.yaml"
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
