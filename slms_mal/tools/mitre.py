"""MITRE ATT&CK technique lookups from a pinned, checksummed STIX bundle (no web scraping)."""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..config_loader import cfg
from ..paths import PROJECT_ROOT

RESOURCES = Path(__file__).resolve().parent.parent / "resources"
STIX_DIR = PROJECT_ROOT / "data" / "mitre"
TECHNIQUE_ID_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
_CITATION_RE = re.compile(r"\(Citation:[^)]*\)")


def stix_manifest() -> dict[str, Any]:
    with open(RESOURCES / "mitre_stix.json") as f:
        return json.load(f)


def stix_path(version: str | None = None) -> Path:
    version = version or str(cfg("enrichment.stix_version", "18.1"))
    return STIX_DIR / f"enterprise-attack-{version}.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=None)
def load_techniques(path: str | None = None, verify: bool = True) -> dict[str, dict[str, Any]]:
    """technique id -> {name, description, deprecated}. Checks the bundle's sha256 against the manifest."""
    if path is None:
        p = stix_path()
        if not p.exists():
            raise FileNotFoundError(f"{p} missing. Run: python scripts/fetch_mitre_attack.py")
        if verify:
            version = str(cfg("enrichment.stix_version", "18.1"))
            expected = stix_manifest()[version]["sha256"]
            actual = sha256_file(p)
            if actual != expected:
                raise ValueError(f"{p}: sha256 {actual} != pinned {expected}")
    else:
        p = Path(path)
    with open(p) as f:
        bundle = json.load(f)
    out: dict[str, dict[str, Any]] = {}
    for obj in bundle.get("objects", []):
        if obj.get("type") != "attack-pattern":
            continue
        tid = next((r.get("external_id") for r in obj.get("external_references", [])
                    if r.get("source_name") == "mitre-attack"), None)
        if not tid:
            continue
        stale = bool(obj.get("revoked") or obj.get("x_mitre_deprecated"))
        if tid in out and not out[tid]["deprecated"] and stale:
            continue  # keep the live object when an id appears twice
        desc = _CITATION_RE.sub("", obj.get("description", "")).strip()
        out[tid] = {"name": obj.get("name", ""), "description": desc, "deprecated": stale}
    return out


def technique_text(tid: str, techniques: dict[str, dict[str, Any]], max_chars: int | None = None) -> str | None:
    """'T1059 Command and Scripting Interpreter: <description>' or None if unknown."""
    t = techniques.get(tid)
    if t is None:
        return None
    max_chars = max_chars or int(cfg("enrichment.description_chars", 1200))
    return f"{tid} {t['name']}: {t['description'][:max_chars]}"


def get_mitre_description(technique_id: str) -> str | None:
    return technique_text(technique_id, load_techniques())


def derive_vocabulary(techniques: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Substitute vocabulary: lower-cased names of live techniques (and the sub-technique part of a
    sub-technique name), mapped to their ids. Names shorter than 2 words are skipped as too generic."""
    vocab: dict[str, set[str]] = {}
    for tid, t in techniques.items():
        if t["deprecated"]:
            continue
        for name in {t["name"], t["name"].split(":")[-1]}:
            term = name.strip().lower()
            if len(term.split()) >= 2:
                vocab.setdefault(term, set()).add(tid)
    return {k: sorted(v) for k, v in sorted(vocab.items())}


def load_vocabulary_file(path: str | Path) -> dict[str, list[str]]:
    vocab: dict[str, list[str]] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            term, _, ids = line.partition("\t")
            vocab[term.strip().lower()] = [i.strip() for i in ids.split(",") if i.strip()]
    return vocab


def get_vocabulary(techniques: dict[str, dict[str, Any]]) -> tuple[dict[str, list[str]], str]:
    """(vocabulary, source label)."""
    path = cfg("enrichment.vocabulary_file")
    if path:
        p = Path(path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return load_vocabulary_file(p), f"file:{p.name}"
    return derive_vocabulary(techniques), "derived:stix-names"
