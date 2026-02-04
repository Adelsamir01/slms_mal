"""Two-agent debate: N rounds, then adjudicate."""
from __future__ import annotations

from typing import Any

from ...models.inference import generate
from ...models.parsing import parse_correct_answers, extract_json
from ..prompts import debate_round_prompt

def run_debate(
    question: str,
    options: list[str],
    model_a: str,
    model_b: str,
    *,
    num_rounds: int = 7,
    evidence_bundle: str = "",
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Run N rounds of debate. evidence_bundle can be empty (pure debate) or pre-filled (hybrid).
    Returns (adjudicated answer letters, trace of rounds).
    """
    trace: list[dict[str, Any]] = []
    history = ""
    last_a: str | None = None
    last_b: str | None = None
    evidence = evidence_bundle or "No additional evidence provided."

    for r in range(num_rounds):
        # Agent A
        prompt_a = debate_round_prompt(question, options, evidence, last_b or "No prior response.", r + 1, True)
        resp_a = generate(model_a, prompt_a, max_new_tokens=1024, temperature=0.3)
        parsed_a = parse_correct_answers(resp_a)
        last_a = resp_a
        trace.append({"round": r + 1, "agent": "A", "response": resp_a[:1500], "answer": parsed_a})

        # Agent B
        prompt_b = debate_round_prompt(question, options, evidence, last_a, r + 1, False)
        resp_b = generate(model_b, prompt_b, max_new_tokens=1024, temperature=0.3)
        parsed_b = parse_correct_answers(resp_b)
        last_b = resp_b
        trace.append({"round": r + 1, "agent": "B", "response": resp_b[:1500], "answer": parsed_b})

    # Adjudicate: use last answer from Agent A (paper uses symmetric matrix; either is fine)
    final = parsed_a if parsed_a is not None else parsed_b
    return (final or [], trace)
