"""Two-agent debate (thesis Ch.4).

* Round 1: each agent answers independently from the single-pass prompt (so round-1 answers equal
  the single-model baselines).
* Round t > 1: each agent sees the context, the full debate history H_{t-1} and the opponent's
  latest response, critiques it, revises, and answers. Both agents in a round see the same history
  (simultaneous turns), which keeps the protocol symmetric in A and B.
* After each round the controller checks agreement; on disagreement it may inject ATT&CK context
  for the techniques listed in the report (debate.mitre_on_disagreement).
* Optional grounding constraint (hybrid): a response whose claims are not supported by the evidence
  is marked invalid (excluded from adjudication) and its unsupported claims are fed back.
* The answer after every round is adjudicated and stored, so a 15-round run gives Fig. 4.4's whole
  round sweep (requires early_stop_on_agreement: false).
"""
from __future__ import annotations

from typing import Any, Callable

from ...config_loader import cfg
from ...models.parsing import parse_correct_answers
from ..grounding import check_grounding
from ..prompts import debate_first_round_prompt, debate_round_prompt
from .adjudicate import adjudicate

GenerateFn = Callable[..., str]
BuildFn = Callable[[str], str]


def _history_text(turns: list[dict[str, Any]], chars: int) -> str:
    if not turns:
        return "(none)"
    return "\n\n".join(f"[Round {t['round']}, {t['role']}]\n{t['response'][:chars]}" for t in turns)


def run_debate(
    question: str,
    options: list[str],
    model_a: str,
    model_b: str,
    *,
    num_rounds: int | None = None,
    context: str = "",
    context_label: str = "Detonation report",
    first_round_prompt: Callable[[str, str], str] | None = None,
    fit: Callable[[str, str, BuildFn], tuple[str, dict[str, Any]]] | None = None,
    grounding_evidence: list[str] | None = None,
    mitre_context: str = "",
    generate_fn: GenerateFn | None = None,
    embedder=None,
) -> tuple[list[str] | None, dict[str, Any]]:
    """
    context: report text (pure debate) or evidence text (hybrid).
    first_round_prompt(model, context) -> prompt; default: independent answer from the context.
    fit(model, context, build) -> (prompt, info): shrinks `context` to the model's window
      (default: no fitting).
    grounding_evidence: when given, the grounding constraint is applied each round.
    Returns (final answer, trace) where trace has turns, per-round adjudicated answers and agreement.
    """
    if generate_fn is None:
        from ...models.inference import generate as generate_fn  # noqa: N813
    num_rounds = num_rounds or int(cfg("debate.rounds", 7))
    chars = int(cfg("debate.history_chars_per_turn", 1500))
    use_mitre = bool(cfg("debate.mitre_on_disagreement", True)) and bool(mitre_context)
    early_stop = bool(cfg("debate.early_stop_on_agreement", False))
    fit = fit or (lambda model, ctx, build: (build(ctx), {}))

    agents = {"A": (model_a, "Agent A"), "B": (model_b, "Agent B")}
    turns: list[dict[str, Any]] = []
    by_round: dict[int, list[str] | None] = {}
    agreement: dict[int, bool] = {}
    feedback = {"A": "", "B": ""}
    inject_mitre = False

    for r in range(1, num_rounds + 1):
        history = [t for t in turns]  # H_{r-1}
        new_turns = []
        for key, (model, role) in agents.items():
            other = "B" if key == "A" else "A"
            purpose = "debate"
            if r == 1 and cfg("debate.independent_first_round", True):
                if first_round_prompt is not None:
                    # the single-pass prompt, fitted with the solo budget, so decode with it too
                    prompt, fit_info, purpose = first_round_prompt(model, context), {}, "solo"
                else:
                    prompt, fit_info = fit(model, context, lambda c: debate_first_round_prompt(
                        context_label, c, question, options))
            else:
                opp_last = next((t["response"] for t in reversed(history) if t["agent"] == other), "(none)")
                hist_txt = _history_text(history, chars)
                mitre = mitre_context if inject_mitre else ""
                fb = feedback[key]
                prompt, fit_info = fit(model, context, lambda c: debate_round_prompt(
                    context_label, c, question, options, hist_txt, opp_last[:chars], r, role, mitre, fb))
            response = generate_fn(model, prompt, purpose=purpose)
            answer = parse_correct_answers(response)
            turn: dict[str, Any] = {"round": r, "agent": key, "role": role, "model": model, "response": response,
                                    "answer": answer, "valid": answer is not None, "mitre_injected": r > 1 and inject_mitre}
            if fit_info.get("cut"):
                turn["context_cut"] = fit_info
            if grounding_evidence is not None:
                g = check_grounding(response, grounding_evidence, embedder=embedder)
                turn["grounding"] = {k: v for k, v in g.items() if k != "unsupported"}
                turn["grounding"]["unsupported"] = g["unsupported"][:5]
                turn["valid"] = turn["valid"] and g["valid"]
                feedback[key] = "\n".join(f"- {c}" for c in g["unsupported"][:5])
            new_turns.append(turn)
        turns.extend(new_turns)
        a, b = (t["answer"] for t in new_turns)
        agreement[r] = bool(a) and bool(b) and sorted(set(a)) == sorted(set(b))
        inject_mitre = use_mitre and not agreement[r]
        # None (parsing error) only if no turn so far gave a parsable answer
        by_round[r] = adjudicate(turns, r) if any(t["answer"] is not None for t in turns) else None
        if early_stop and agreement[r]:
            break

    final = by_round[max(by_round)] if by_round else None
    trace = {"turns": turns, "answer_by_round": by_round, "agreement_by_round": agreement,
             "rounds_run": max(by_round) if by_round else 0}
    return final, trace
