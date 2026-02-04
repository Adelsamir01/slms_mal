"""Agentic pipeline: ingestion -> enrichment -> tool_search -> evidence_miner -> reasoning -> verifier."""
from __future__ import annotations

from typing import Any

from ..state import OrchestrationState
from .ingestion import run_ingestion
from .enrichment import run_enrichment
from .tool_search import run_tool_search
from .evidence_miner import run_evidence_miner
from .reasoning import run_reasoning
from .verifier import run_verifier

def run_agentic(
    sha256: str,
    attack_type: str,
    question: str,
    options: list[str],
    model_name: str,
    *,
    with_tools: bool = True,
    confidence_threshold: float = 0.3,
) -> tuple[list[str], OrchestrationState]:
    """
    Run full agentic pipeline. Returns (final_answer letters, state).
    """
    state = run_ingestion(sha256, attack_type)
    state = run_enrichment(state)
    state = run_tool_search(state, question, with_tools=with_tools)
    state = run_evidence_miner(state, question, confidence_threshold=confidence_threshold)
    state = run_reasoning(state, model_name, question, options)
    state = run_verifier(state)
    return state.final_answer, state
