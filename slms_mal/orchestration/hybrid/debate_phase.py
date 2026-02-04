"""Debate phase with evidence bundle (reuse debate loop)."""
from __future__ import annotations

from ..debate.loop import run_debate

def run_hybrid_debate(
    question: str,
    options: list[str],
    evidence_bundle: str,
    model_a: str,
    model_b: str,
    *,
    num_rounds: int = 7,
) -> tuple[list[str], list]:
    """Run debate with pre-collected evidence. Returns (answer, trace)."""
    return run_debate(question, options, model_a, model_b, num_rounds=num_rounds, evidence_bundle=evidence_bundle)
