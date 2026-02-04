"""Consult: tested agent + expert; N rounds."""
from __future__ import annotations

from typing import Any

from ...models.inference import generate
from ...models.parsing import parse_correct_answers
from ..prompts import consult_expert_prompt, consult_tested_prompt
from .extract_question import extract_question

def run_consult(
    question: str,
    options: list[str],
    tested_model: str,
    expert_model: str,
    *,
    num_rounds: int = 7,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Tested agent gets full task; expert gets only extracted question per round.
    Returns (final answer letters, trace).
    """
    trace: list[dict[str, Any]] = []
    expert_advice_accum: list[str] = []

    last_answer: list[str] = []
    for r in range(num_rounds):
        # Tested agent: full question + options + accumulated expert advice
        advice_text = "\n".join(expert_advice_accum) if expert_advice_accum else "No expert advice yet."
        prompt_tested = consult_tested_prompt(question, options, advice_text, r + 1)
        resp_tested = generate(tested_model, prompt_tested, max_new_tokens=1024, temperature=0.2)
        parsed = parse_correct_answers(resp_tested)
        if parsed:
            last_answer = parsed
        trace.append({"round": r + 1, "tested_response": resp_tested[:1000], "answer": parsed})

        # Extract sub-question for expert (at most one per round)
        sub_q = extract_question(resp_tested)
        if sub_q:
            prompt_expert = consult_expert_prompt(sub_q)
            expert_resp = generate(expert_model, prompt_expert, max_new_tokens=256, temperature=0.0)
            expert_advice_accum.append(expert_resp[:500])

    return (last_answer, trace)
