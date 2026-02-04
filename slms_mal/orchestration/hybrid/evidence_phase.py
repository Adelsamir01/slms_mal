"""Evidence collection: ingestion -> enrichment -> tool_search -> evidence_miner -> E_final."""
from __future__ import annotations

from typing import Any

from ..state import OrchestrationState
from ..agentic.ingestion import run_ingestion
from ..agentic.enrichment import run_enrichment
from ..agentic.tool_search import run_tool_search
from ..agentic.evidence_miner import run_evidence_miner

def run_evidence_phase(
    sha256: str,
    attack_type: str,
    question: str,
    *,
    with_tools: bool = True,
    confidence_threshold: float = 0.3,
) -> tuple[str, OrchestrationState]:
    """
    Build evidence bundle E_final as text. Returns (evidence_bundle_str, state).
    """
    state = run_ingestion(sha256, attack_type)
    state = run_enrichment(state)
    state = run_tool_search(state, question, with_tools=with_tools)
    state = run_evidence_miner(state, question, confidence_threshold=confidence_threshold)
    parts: list[str] = []
    for item in state.evidence_items:
        parts.append(item["snippet"])
    parts.extend(state.report_chunks[:5])
    bundle = "\n\n---\n\n".join(parts) if parts else "No evidence collected."
    return (bundle, state)
