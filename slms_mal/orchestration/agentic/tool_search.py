"""Generate and run grep/jq over report; append results to state."""
from __future__ import annotations

import json
from pathlib import Path

from ...paths import get_hybrid_analysis_dir
from ...tools.sandbox import run_sandboxed
from ..state import OrchestrationState

def run_tool_search(state: OrchestrationState, question: str, with_tools: bool = True) -> OrchestrationState:
    """
    If with_tools: run jq/grep over report dir (report is JSON file at attack_type/sha256).
    Append stdout to state.tool_results.
    """
    if not with_tools:
        return state
    base = get_hybrid_analysis_dir() / state.attack_type
    report_file = base / state.sha256
    if not report_file.exists():
        return state
    results: list[str] = []
    # Simple jq queries over report (key sections)
    for key in ("mitre_attcks", "signatures", "processes"):
        try:
            out, err, code = run_sandboxed(
                ["sh", "-c", f'jq -c ".{key}" "{report_file}" 2>/dev/null | head -c 16000'],
                cwd=base,
                timeout_sec=10,
            )
            if code == 0 and out.strip():
                results.append(f"{key}: {out[:8000]}")
        except Exception:
            pass
    state.tool_results.extend(results)
    return state
