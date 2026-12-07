"""Ingestion agent: parse a Hybrid Analysis report into field-preserving sections, then chunk.

Thesis Ch.4: sections "process inventory, network telemetry, filesystem modifications, registry
changes, and extracted strings"; each section chunked at <= 512 tokens with 64-token overlap.

The CyberSOCEval reports have no top-level network/registry/strings fields: that telemetry lives in
`signatures`, labelled by `origin` and `category`. The mapping below routes every report field and
every signature to exactly one section, so nothing in the report is dropped
(tests/test_ingestion.py checks this on real reports).
"""
from __future__ import annotations

import json
from typing import Any

from ...config_loader import cfg
from ...paths import get_report_path
from ...tools.tokenization import SpanFn, get_span_fn
from ..state import OrchestrationState

SECTION_ORDER = [
    "summary",
    "process_inventory",
    "network_telemetry",
    "filesystem_changes",
    "registry_changes",
    "extracted_strings",
    "mitre_attack",
    "behaviour_signatures",
]

_SUMMARY_KEYS = [
    "sha256", "submit_name", "type", "size", "vx_family", "verdict", "threat_score", "threat_level",
    "av_detect", "network_mode", "total_processes", "total_signatures", "total_network_connections",
    "certificates_validation_message", "is_certificates_valid",
]
_FIELD_SECTION = {
    "processes": "process_inventory",
    "extracted_files": "filesystem_changes",
    "file_metadata": "filesystem_changes",
    "certificates": "filesystem_changes",
    "mitre_attcks": "mitre_attack",
}


def signature_section(sig: dict[str, Any]) -> str:
    origin = str(sig.get("origin", ""))
    category = str(sig.get("category", ""))
    if origin == "Network Traffic" or category == "Network Related":
        return "network_telemetry"
    if origin == "Registry Access":
        return "registry_changes"
    if origin in ("Binary File", "Created Mutant", "Monitored Target") and "file" in sig.get("name", "").lower():
        return "filesystem_changes"
    if origin in ("File/Memory", "Static Parser", "YARA Signature"):
        return "extracted_strings"
    return "behaviour_signatures"


def _render(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=False)


def extract_sections(report: dict[str, Any]) -> dict[str, list[str]]:
    """Section name -> list of records (one JSON line per process / signature / file / field)."""
    sections: dict[str, list[str]] = {s: [] for s in SECTION_ORDER}
    for key, value in report.items():
        if key in _SUMMARY_KEYS:
            sections["summary"].append(f"{key}: {_render(value)}")
        elif key == "signatures":
            for sig in value or []:
                sections[signature_section(sig)].append(_render(sig))
        elif key in _FIELD_SECTION:
            items = value if isinstance(value, list) else [value]
            for item in items:
                sections[_FIELD_SECTION[key]].append(_render(item) if key != "file_metadata" else
                                                     f"file_metadata: {_render(item)}")
        else:  # unknown field: keep it rather than drop it
            sections["summary"].append(f"{key}: {_render(value)}")
    return {k: v for k, v in sections.items() if v}


def chunk_text(text: str, spans: list[tuple[int, int]], max_tokens: int, overlap: int) -> list[str]:
    """Windows of <= max_tokens tokens with `overlap` tokens shared between neighbours."""
    if not spans:
        return [text] if text.strip() else []
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")
    out: list[str] = []
    step = max_tokens - overlap
    start = 0
    while True:
        window = spans[start:start + max_tokens]
        out.append(text[window[0][0]:window[-1][1]])
        if start + max_tokens >= len(spans):
            break
        start += step
    return out


def chunk_report(
    report: dict[str, Any],
    *,
    max_tokens: int | None = None,
    overlap: int | None = None,
    span_fn: SpanFn | None = None,
) -> list[dict[str, Any]]:
    """Return [{section, index, text}] chunks, in SECTION_ORDER."""
    max_tokens = max_tokens or int(cfg("chunking.max_tokens", 512))
    overlap = int(cfg("chunking.overlap_tokens", 64)) if overlap is None else overlap
    if span_fn is None:
        span_fn = get_span_fn(cfg("chunking.tokenizer", "regex"))
    chunks: list[dict[str, Any]] = []
    for section, records in extract_sections(report).items():
        text = f"[{section}]\n" + "\n".join(records)
        for i, piece in enumerate(chunk_text(text, span_fn(text), max_tokens, overlap)):
            if i > 0:
                piece = f"[{section} (cont.)]\n" + piece
            chunks.append({"section": section, "index": i, "text": piece})
    return chunks


def run_ingestion(sha256: str, attack_type: str, *, span_fn: SpanFn | None = None) -> OrchestrationState:
    """Load the report and fill state.report_raw / report_chunks / chunk_meta."""
    path = get_report_path(sha256, attack_type)
    if not path.exists():
        raise FileNotFoundError(f"Report not found: {path}. Run scripts/ensure_benchmark_data.py")
    with open(path) as f:
        report = json.load(f)
    state = OrchestrationState(sha256=sha256, attack_type=attack_type, report_raw=report, report_path=str(path))
    chunks = chunk_report(report, span_fn=span_fn)
    state.report_chunks = [c["text"] for c in chunks]
    state.chunk_meta = [{"section": c["section"], "index": c["index"]} for c in chunks]
    return state
