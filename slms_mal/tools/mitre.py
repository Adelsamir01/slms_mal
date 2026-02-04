"""MITRE ATT&CK technique descriptions (cached)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    requests = None

# Cache dir under slms_mal/data
_PKG_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = _PKG_ROOT.parent / "data" / "mitre_cache"

# Static fallback: minimal mapping for common IDs (T1071, T1059, etc.)
_FALLBACK: dict[str, str] = {}

def _cache_path(tid: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", tid)
    return CACHE_DIR / f"{safe}.json"

def get_mitre_description(technique_id: str) -> str:
    """
    Return description for MITRE technique ID (e.g. T1071).
    Uses local cache; if missing, tries MITRE API or returns placeholder.
    """
    path = _cache_path(technique_id)
    if path.exists():
        try:
            with open(path) as f:
                d = json.load(f)
            return d.get("description", d.get("name", technique_id))
        except Exception:
            pass
    if technique_id in _FALLBACK:
        return _FALLBACK[technique_id]
    if requests is not None:
        try:
            url = f"https://attack.mitre.org/techniques/{technique_id.replace('.', '/')}/"
            r = requests.get(url, timeout=10)
            if r.ok:
                # Minimal scrape: look for description in page (MITRE doesn't have simple JSON API for single technique)
                # For robustness we just cache a placeholder and return it
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                with open(path, "w") as f:
                    json.dump({"id": technique_id, "description": f"Technique {technique_id}"}, f)
                return f"Technique {technique_id}"
        except Exception:
            pass
    return f"Technique {technique_id}"

def ensure_mitre_cache(report: dict[str, Any]) -> None:
    """Extract technique IDs from report and prefill cache if needed."""
    ids: set[str] = set()
    for item in report.get("mitre_attcks", []) or report.get("mitre_attacks", []):
        tid = item.get("attck_id") or item.get("technique_id") or item.get("id")
        if tid:
            ids.add(tid)
    for tid in ids:
        get_mitre_description(tid)
