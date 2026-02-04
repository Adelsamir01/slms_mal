"""Load Hybrid Analysis report and chunk it."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ...paths import get_report_path
from ..state import OrchestrationState

def chunk_report(report: dict[str, Any], max_chunk_chars: int = 8000) -> list[str]:
    """Split report into text chunks by section."""
    chunks: list[str] = []
    buf: list[str] = []

    def flush():
        if buf:
            chunks.append("\n".join(buf))
            buf.clear()

    def add(key: str, val: Any):
        if val is None:
            return
        s = str(val) if not isinstance(val, (dict, list)) else json.dumps(val, indent=0)
        if len(s) > max_chunk_chars:
            flush()
            for i in range(0, len(s), max_chunk_chars):
                chunks.append(s[i : i + max_chunk_chars])
        else:
            buf.append(f"{key}: {s}")
            if sum(len(x) for x in buf) >= max_chunk_chars:
                flush()

    for key in ("sha256", "vx_family", "threat_score", "threat_level", "verdict", "processes", "mitre_attcks", "signatures", "network_mode"):
        if key in report:
            add(key, report[key])
    flush()
    return chunks if chunks else [json.dumps(report)[:max_chunk_chars]]

def run_ingestion(sha256: str, attack_type: str) -> OrchestrationState:
    """Load report and fill state.report_raw, state.report_chunks."""
    path = get_report_path(sha256, attack_type)
    if not path.exists():
        raise FileNotFoundError(f"Report not found: {path}. Init CyberSOCEval_data and ensure hybrid-analysis/ is present.")
    with open(path) as f:
        report = json.load(f)
    state = OrchestrationState(sha256=sha256, attack_type=attack_type, report_raw=report)
    state.report_chunks = chunk_report(report)
    return state
