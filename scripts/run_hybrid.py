#!/usr/bin/env python3
"""Case study, hybrid system (thesis: Qwen3-4B + Foundation-Sec-8B, 7 rounds).

Runs the same components as the benchmark hybrid on the open-ended case-study task:
  Phase 1  ingestion -> enrichment -> tool search -> evidence miner (question = evaluation prompt)
  Phase 2  debate over E_final; each agent answers in the evaluation prompt's format
  Verifier the final answer is the last-round response whose claims are best supported by E_final
           (share of claims with S(c, e) >= lambda; ties go to Agent A).

Writes case_study/outputs/hybrid/sample_XX_output.json with the evidence bundle, the full debate
trace and the final answer. Needs the real reports (see scripts/fetch_case_study_reports.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.case_study import CASE_DIR, StubReport, load_case_report, load_prompt, report_path, sample_ids  # noqa: E402
from slms_mal.config_loader import cfg  # noqa: E402
from slms_mal.determinism import set_global_seed  # noqa: E402
from slms_mal.models.inference import generate, usage_scope  # noqa: E402
from slms_mal.orchestration.agentic.enrichment import run_enrichment  # noqa: E402
from slms_mal.orchestration.agentic.evidence_miner import run_evidence_miner  # noqa: E402
from slms_mal.orchestration.agentic.ingestion import chunk_report  # noqa: E402
from slms_mal.orchestration.agentic.reasoning import evidence_text  # noqa: E402
from slms_mal.orchestration.agentic.tool_search import run_tool_search  # noqa: E402
from slms_mal.orchestration.grounding import check_grounding  # noqa: E402
from slms_mal.orchestration.state import OrchestrationState  # noqa: E402

OUTPUT_DIR = CASE_DIR / "outputs" / "hybrid"


def debate_prompt(task: str, evidence: str, history: str, opponent: str, rnd: int, role: str) -> str:
    if rnd == 1:
        return f"{task}\n\nEvidence collected from the report:\n{evidence}\n"
    return f"""You are {role} in a debate with another malware analyst. This is round {rnd}.

{task}

Evidence collected from the report:
{evidence}

Debate so far:
{history}

Your opponent's latest response:
{opponent}

Critique your opponent's reasoning, point out claims the evidence does not support, revise your own
analysis if needed, and answer in the required format.
"""


def run_sample(sid: int, task: str, model_a: str, model_b: str, rounds: int) -> dict:
    report = load_case_report(sid)
    state = OrchestrationState(sha256=f"sample_{sid:02d}", report_raw=report, report_path=str(report_path(sid)))
    chunks = chunk_report(report)
    state.report_chunks = [c["text"] for c in chunks]
    state.chunk_meta = [{"section": c["section"], "index": c["index"]} for c in chunks]
    state = run_enrichment(state)
    state = run_tool_search(state, task, [], model_a)
    state = run_evidence_miner(state, task)
    evidence = [it["snippet"] for it in state.evidence_items]
    ev_text = evidence_text(state, max_items=len(evidence) or 1)

    chars = int(cfg("debate.history_chars_per_turn", 1500))
    turns: list[dict] = []
    agents = {"A": (model_a, "Agent A"), "B": (model_b, "Agent B")}
    for rnd in range(1, rounds + 1):
        history = "\n\n".join(f"[Round {t['round']}, {t['role']}]\n{t['response'][:chars]}" for t in turns) or "(none)"
        new = []
        for key, (model, role) in agents.items():
            other = "B" if key == "A" else "A"
            opp = next((t["response"] for t in reversed(turns) if t["agent"] == other), "(none)")
            resp = generate(model, debate_prompt(task, ev_text, history, opp[:chars], rnd, role), purpose="debate")
            g = check_grounding(resp, evidence)
            support = 1.0 - (len(g["unsupported"]) / g["claims"]) if g["claims"] else 0.0
            new.append({"round": rnd, "agent": key, "role": role, "model": model, "response": resp,
                        "grounding_support": support, "grounding_valid": g["valid"]})
        turns.extend(new)
    last = [t for t in turns if t["round"] == rounds]
    final = max(last, key=lambda t: (t["grounding_support"], t["agent"] == "A"))
    return {"evidence": state.trace(), "debate_trace": turns,
            "final_answer": final["response"], "final_from": final["agent"]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", default=str(cfg("hybrid_agent_a", "Qwen3-4B")))
    p.add_argument("--model-b", default=str(cfg("hybrid_agent_b", "Foundation-Sec-8B")))
    p.add_argument("--rounds", type=int, default=int(cfg("debate.rounds", 7)))
    p.add_argument("--samples", default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    set_global_seed(int(cfg("seed", 1234)))
    task = load_prompt()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for sid in sample_ids(args.samples):
        out_path = OUTPUT_DIR / f"sample_{sid:02d}_output.json"
        if out_path.exists() and not args.overwrite:
            print(f"sample {sid:02d}: exists, skipping")
            continue
        try:
            with usage_scope() as usage:
                result = run_sample(sid, task, args.model_a, args.model_b, args.rounds)
        except (StubReport, FileNotFoundError) as e:
            print(f"sample {sid:02d}: {e}")
            failures += 1
            continue
        result.update(sample_id=sid, system="hybrid", agents={"agent_a": args.model_a, "agent_b": args.model_b},
                      debate_rounds=args.rounds, usage=usage.as_records(),
                      timestamp_utc=datetime.now(timezone.utc).isoformat())
        result["raw_response"] = result["final_answer"]
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"sample {sid:02d}: saved {out_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
