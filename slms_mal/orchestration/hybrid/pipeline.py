"""Hybrid: evidence_phase -> debate_phase -> verifier."""
from __future__ import annotations

from .evidence_phase import run_evidence_phase
from .debate_phase import run_hybrid_debate
from .verifier import run_hybrid_verifier

def run_hybrid(
    sha256: str,
    attack_type: str,
    question: str,
    options: list[str],
    model_a: str,
    model_b: str,
    *,
    num_rounds: int = 7,
    with_tools: bool = True,
    confidence_threshold: float = 0.3,
) -> tuple[list[str], list]:
    """
    Run hybrid pipeline: evidence collection then evidence-grounded debate.
    Returns (final_answer letters, debate_trace).
    """
    evidence_bundle, _ = run_evidence_phase(
        sha256, attack_type, question,
        with_tools=with_tools,
        confidence_threshold=confidence_threshold,
    )
    answer, trace = run_hybrid_debate(
        question, options, evidence_bundle,
        model_a, model_b,
        num_rounds=num_rounds,
    )
    answer = run_hybrid_verifier(answer, evidence_bundle)
    return (answer, trace)
