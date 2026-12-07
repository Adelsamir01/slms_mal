"""Reasoning agent: answer from the evidence bundle."""
from __future__ import annotations

from typing import Callable

from ...config_loader import cfg
from ...models.parsing import parse_correct_answers
from ..prompts import agentic_reasoning_prompt
from ..state import OrchestrationState


def evidence_text(state: OrchestrationState, max_items: int | None = None) -> str:
    max_items = max_items or int(cfg("reasoning.max_evidence_items", 15))
    items = state.evidence_items[:max_items]
    if not items:
        return "(no evidence passed the relevance threshold)"
    return "\n\n".join(f"[{i + 1}] ({it['source']}, relevance {it['confidence']:.2f})\n{it['snippet']}"
                       for i, it in enumerate(items))


def run_reasoning(state: OrchestrationState, model_name: str, question: str, options: list[str],
                  *, generate_fn: Callable[..., str] | None = None, fit=None) -> OrchestrationState:
    """fit(model, purpose, text, build) -> (prompt, info) shrinks the evidence text (lowest-ranked
    items are at the end) to the model's context; default: slms_mal.benchmark.fit_prompt_for_model."""
    if generate_fn is None:
        from ...models.inference import generate as generate_fn  # noqa: N813
    if fit is None:
        from ...benchmark import fit_prompt_for_model as fit
    prompt, info = fit(model_name, "reasoning", evidence_text(state),
                       lambda ev: agentic_reasoning_prompt(ev, question, options))
    if info.get("cut"):
        state.verification["evidence_cut_to_fit"] = info
    raw = generate_fn(model_name, prompt, purpose="reasoning")
    state.final_answer = parse_correct_answers(raw)  # None = parsing error
    state.rationale = raw
    return state
