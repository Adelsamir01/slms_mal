"""Agentic verifier: check the selected answer is supported by the evidence bundle.

Default action is `flag` (record support only); set grounding.agentic_verifier_action: fallback to
replace unsupported answers as the hybrid verifier does. See slms_mal/orchestration/grounding.py.
"""
from __future__ import annotations

from ...config_loader import cfg
from ..grounding import verify
from ..state import OrchestrationState


def run_verifier(state: OrchestrationState, options: list[str] | None = None, *, action: str | None = None,
                 embedder=None) -> OrchestrationState:
    action = action or str(cfg("grounding.agentic_verifier_action", "flag"))
    evidence = [it["snippet"] for it in state.evidence_items]
    answer, report = verify(state.final_answer, state.rationale, options or [], evidence, action=action,
                            embedder=embedder)
    state.final_answer = answer
    state.verification = report
    return state
