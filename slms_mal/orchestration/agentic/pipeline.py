"""Agentic pipeline: ingestion -> enrichment -> tool search -> evidence miner -> reasoning -> verifier."""
from __future__ import annotations

from ..state import OrchestrationState
from .enrichment import run_enrichment
from .evidence_miner import run_evidence_miner
from .ingestion import run_ingestion
from .reasoning import run_reasoning
from .tool_search import run_tool_search
from .verifier import run_verifier


def collect_evidence(sha256: str, attack_type: str, question: str, options: list[str], model_name: str,
                     *, with_tools: bool = True, generate_fn=None, embedder=None) -> OrchestrationState:
    """Evidence phase shared by the agentic and hybrid systems."""
    state = run_ingestion(sha256, attack_type)
    state = run_enrichment(state)
    state = run_tool_search(state, question, options, model_name, with_tools=with_tools, generate_fn=generate_fn)
    state = run_evidence_miner(state, question, embedder=embedder)
    return state


def run_agentic(
    sha256: str,
    attack_type: str,
    question: str,
    options: list[str],
    model_name: str,
    *,
    with_tools: bool = True,
    verifier: bool = True,
    generate_fn=None,
    embedder=None,
    fit=None,
) -> tuple[list[str], OrchestrationState]:
    """Returns (answer letters, state with the full trace)."""
    state = collect_evidence(sha256, attack_type, question, options, model_name, with_tools=with_tools,
                             generate_fn=generate_fn, embedder=embedder)
    state = run_reasoning(state, model_name, question, options, generate_fn=generate_fn, fit=fit)
    if verifier:
        state = run_verifier(state, options, embedder=embedder)
    return state.final_answer, state
