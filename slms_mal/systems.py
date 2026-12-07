"""Run one benchmark question through one system. Used by every runner script."""
from __future__ import annotations

from typing import Any, Callable

from .benchmark import fit_prompt_for_model, load_report, question_report_text, solo_prompt
from .config_loader import cfg
from .models.parsing import parse_correct_answers
from .orchestration.agentic.pipeline import run_agentic
from .orchestration.consult.loop import run_consult
from .orchestration.debate.loop import run_debate
from .orchestration.hybrid.pipeline import run_hybrid
from .tools.mitre import load_techniques, technique_text

SYSTEMS = ("solo", "agentic", "debate", "consult", "hybrid")


def mitre_context_for(q: dict[str, Any], max_items: int = 5, chars: int = 400) -> str:
    """ATT&CK descriptions for the techniques the report itself lists (debate moderator context)."""
    report = load_report(q["sha256"], q["attack"])
    techniques = load_techniques()
    ids: list[str] = []
    for item in report.get("mitre_attcks", []) or []:
        tid = item.get("attck_id")
        if tid and tid not in ids:
            ids.append(tid)
    texts = [technique_text(t, techniques, chars) for t in ids]
    return "\n".join(t for t in texts if t)[: max_items * (chars + 80)]


def _gen(generate_fn: Callable[..., str] | None) -> Callable[..., str]:
    if generate_fn is not None:
        return generate_fn
    from .models.inference import generate

    return generate


def _pure_debate(q: dict[str, Any], model_a: str, model_b: str, rounds: int | None, generate_fn, embedder):
    report_str = question_report_text(q)
    question, options = q["question"], q["options"]

    def first(model: str, ctx: str) -> str:
        return fit_prompt_for_model(model, "solo", ctx, lambda c: solo_prompt(c, question, options))[0]

    def fit(model: str, ctx: str, build):
        return fit_prompt_for_model(model, "debate", ctx, build)

    mitre = mitre_context_for(q) if cfg("debate.mitre_on_disagreement", True) else ""
    return run_debate(question, options, model_a, model_b, num_rounds=rounds, context=report_str,
                      context_label="Detonation report", first_round_prompt=first, fit=fit,
                      mitre_context=mitre, generate_fn=generate_fn, embedder=embedder)


def run_question(
    system: str,
    q: dict[str, Any],
    *,
    model_a: str,
    model_b: str | None = None,
    rounds: int | None = None,
    ablate: tuple[str, ...] = (),
    with_tools: bool = True,
    generate_fn: Callable[..., str] | None = None,
    embedder=None,
) -> dict[str, Any]:
    """Returns {predicted_options, trace, ...}. predicted_options None means no parsable answer (a parsing
    error); [] is an explicit empty answer, scored as wrong."""
    question, options = q["question"], q["options"]
    if system == "solo":
        report_str = question_report_text(q)
        prompt, fit = fit_prompt_for_model(model_a, "solo", report_str, lambda c: solo_prompt(c, question, options))
        raw = _gen(generate_fn)(model_a, prompt, purpose="solo")
        return {"predicted_options": parse_correct_answers(raw, mode="upstream"), "trace": {"raw_response": raw, "report_fit": fit}}
    if system == "agentic":
        ans, state = run_agentic(q["sha256"], q["attack"], question, options, model_a, with_tools=with_tools,
                                 generate_fn=generate_fn, embedder=embedder, fit=fit_prompt_for_model)
        return {"predicted_options": ans, "trace": state.trace()}
    if model_b is None:
        raise ValueError(f"{system} needs --model-b")
    if system == "debate":
        ans, trace = _pure_debate(q, model_a, model_b, rounds, generate_fn, embedder)
        return {"predicted_options": ans, "trace": trace}
    if system == "consult":
        report_str = question_report_text(q)

        def task_prompt_for(model: str, wrap) -> str:
            return fit_prompt_for_model(model, "consult_tested", report_str,
                                        lambda c: wrap(solo_prompt(c, question, options)))[0]

        ans, trace = run_consult(task_prompt_for, model_a, model_b, num_rounds=rounds, generate_fn=generate_fn)
        return {"predicted_options": ans, "trace": trace}
    if system == "hybrid":
        abl = tuple(ablate) + (() if with_tools else ("tools",))
        mitre = mitre_context_for(q) if cfg("debate.mitre_on_disagreement", True) else ""
        ans, trace = run_hybrid(
            q["sha256"], q["attack"], question, options, model_a, model_b, num_rounds=rounds, ablate=abl,
            pure_debate=lambda: _pure_debate(q, model_a, model_b, rounds, generate_fn, embedder),
            mitre_context=mitre, generate_fn=generate_fn, embedder=embedder, fit=fit_prompt_for_model)
        return {"predicted_options": ans, "trace": trace}
    raise ValueError(f"unknown system {system!r}; choose from {SYSTEMS}")
