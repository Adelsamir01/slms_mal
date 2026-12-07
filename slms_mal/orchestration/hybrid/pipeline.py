"""Hybrid evidence-grounded debate (thesis Ch.4, Fig. 4.2).

Phase 1: evidence collection (ingestion, enrichment, tool search, evidence miner) -> E_final.
Phase 2: debate between Agent A and Agent B over E_final, with the grounding constraint
         (lambda = 0.55) applied to every response.
Verifier: if the final debate answer is not grounded, fall back to the evidence-supported answer.

Ablations (Table 4.4), each independent:
  evidence  -> pure debate over the report (no E_final, no grounding, no verifier)
  debate    -> pure agentic system with Agent A
  grounding -> no grounding check inside the debate (verifier still runs)
  verifier  -> no post-debate verifier (grounding still applies inside the debate)
  tools     -> evidence collection without tool search
"""
from __future__ import annotations

from typing import Any, Callable

from ...config_loader import cfg
from ..agentic.pipeline import collect_evidence, run_agentic
from ..agentic.reasoning import evidence_text
from ..debate.loop import run_debate
from ..grounding import verify

ABLATIONS = ("evidence", "debate", "grounding", "verifier", "tools")


def run_hybrid(
    sha256: str,
    attack_type: str,
    question: str,
    options: list[str],
    model_a: str,
    model_b: str,
    *,
    num_rounds: int | None = None,
    ablate: tuple[str, ...] | list[str] = (),
    pure_debate: Callable[[], tuple[list[str], dict[str, Any]]] | None = None,
    mitre_context: str = "",
    generate_fn=None,
    embedder=None,
    fit=None,
) -> tuple[list[str], dict[str, Any]]:
    """Returns (answer, trace). `pure_debate` runs the report-based debate for the `evidence` ablation."""
    ablate = set(ablate)
    unknown = ablate - set(ABLATIONS)
    if unknown:
        raise ValueError(f"unknown ablation(s) {sorted(unknown)}; choose from {ABLATIONS}")
    if "evidence" in ablate:
        if pure_debate is None:
            raise ValueError("the evidence ablation needs pure_debate (debate over the report)")
        answer, trace = pure_debate()
        return answer, {"ablate": sorted(ablate), "debate": trace}
    with_tools = "tools" not in ablate
    if "debate" in ablate:
        answer, state = run_agentic(sha256, attack_type, question, options, model_a, with_tools=with_tools,
                                    verifier="verifier" not in ablate, generate_fn=generate_fn, embedder=embedder,
                                    fit=fit)
        return answer, {"ablate": sorted(ablate), "evidence": state.trace()}

    state = collect_evidence(sha256, attack_type, question, options, model_a, with_tools=with_tools,
                             generate_fn=generate_fn, embedder=embedder)
    evidence = [it["snippet"] for it in state.evidence_items]
    ev_text = evidence_text(state, max_items=len(state.evidence_items) or 1)
    answer, dtrace = run_debate(
        question, options, model_a, model_b,
        num_rounds=num_rounds,
        context=ev_text,
        context_label="Evidence collected from the detonation report",
        grounding_evidence=None if "grounding" in ablate else evidence,
        mitre_context=mitre_context,
        fit=(lambda m, c, b: fit(m, "debate", c, b)) if fit else None,
        generate_fn=generate_fn,
        embedder=embedder,
    )
    trace: dict[str, Any] = {"ablate": sorted(ablate), "evidence": state.trace(), "debate": dtrace}
    if "verifier" not in ablate:
        last_turns = [t for t in dtrace["turns"] if t["round"] == dtrace["rounds_run"]]
        rationale = "\n".join(t["response"] for t in last_turns)
        answer, report = verify(answer, rationale, options, evidence,
                                action=str(cfg("grounding.hybrid_verifier_action", "fallback")), embedder=embedder)
        trace["verifier"] = report
    return answer, trace
