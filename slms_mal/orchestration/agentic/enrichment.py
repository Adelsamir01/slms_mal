"""Enrich state with MITRE ATT&CK descriptions."""
from __future__ import annotations

from ...tools.mitre import ensure_mitre_cache, get_mitre_description
from ..state import OrchestrationState

def run_enrichment(state: OrchestrationState) -> OrchestrationState:
    """Extract MITRE IDs from report, fetch descriptions, append to state.enrichments."""
    if not state.report_raw:
        return state
    ensure_mitre_cache(state.report_raw)
    ids = set()
    for item in state.report_raw.get("mitre_attcks", []) or state.report_raw.get("mitre_attacks", []):
        tid = item.get("attck_id") or item.get("technique_id") or item.get("id")
        if tid:
            ids.add(tid)
    for tid in ids:
        state.enrichments.append(get_mitre_description(tid))
    return state
