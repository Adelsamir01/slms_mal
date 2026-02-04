"""Single-pass reasoning over evidence -> final answer."""
from __future__ import annotations

from ...models.inference import generate
from ...models.parsing import parse_correct_answers
from ..state import OrchestrationState
from ..prompts import agentic_reasoning_prompt

def run_reasoning(
    state: OrchestrationState,
    model_name: str,
    question: str,
    options: list[str],
) -> OrchestrationState:
    """Build prompt from evidence, call model, parse answer into state.final_answer."""
    evidence_text = "\n\n".join(
        item["snippet"] for item in state.evidence_items[:15]
    ) or "\n".join(state.report_chunks[:3])
    prompt = agentic_reasoning_prompt(evidence_text, question, options)
    raw = generate(model_name, prompt, max_new_tokens=512, temperature=0.0)
    parsed = parse_correct_answers(raw)
    state.final_answer = parsed or []
    state.rationale = raw[:2000]
    return state
