"""Consult: the tested agent owns the full task (report, question, options); the expert only sees
the extracted sub-question (thesis Ch.4):
    q_sub^(t) = psi(r_t^(A));  e_t = M_E(q_sub^(t));  r_{t+1}^(A) = M_A(q_task, H_E)
"""
from __future__ import annotations

from typing import Any, Callable

from ...config_loader import cfg
from ...models.parsing import parse_correct_answers
from ..prompts import consult_expert_prompt, consult_tested_prompt
from .extract_question import extract_question


def run_consult(
    task_prompt_for: Callable[[str, Callable[[str], str]], str],
    tested_model: str,
    expert_model: str,
    *,
    num_rounds: int | None = None,
    generate_fn: Callable[..., str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """
    task_prompt_for(model, wrap) -> prompt: builds the single-pass benchmark prompt (report fitted to
    the model's context) and passes it through `wrap`, which adds the consult instructions.
    Returns (last parsed answer, trace).
    """
    if generate_fn is None:
        from ...models.inference import generate as generate_fn  # noqa: N813
    num_rounds = num_rounds or int(cfg("consult.rounds", 7))
    advice_chars = int(cfg("consult.expert_advice_chars", 500))
    history: list[dict[str, str]] = []
    rounds: list[dict[str, Any]] = []
    answer: list[str] | None = None  # None until the tested agent gives a parsable answer
    for r in range(1, num_rounds + 1):
        hist = "\n".join(f"Q: {h['question']}\nA: {h['advice']}" for h in history) or "(none yet)"
        prompt = task_prompt_for(tested_model, lambda task: consult_tested_prompt(task, hist, r))
        resp = generate_fn(tested_model, prompt, purpose="consult_tested")
        parsed = parse_correct_answers(resp)
        # last non-empty answer; an explicit [] only if nothing else was given; None if nothing parsed
        if parsed or (parsed is not None and not answer):
            answer = parsed
        entry: dict[str, Any] = {"round": r, "tested_response": resp, "answer": parsed}
        sub_q = extract_question(resp)
        if sub_q:
            advice = generate_fn(expert_model, consult_expert_prompt(sub_q), purpose="consult_expert")
            history.append({"question": sub_q, "advice": advice[:advice_chars]})
            entry.update(sub_question=sub_q, expert_response=advice)
        rounds.append(entry)
    return answer, {"rounds": rounds, "expert_history": history}
