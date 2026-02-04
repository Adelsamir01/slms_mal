#!/usr/bin/env python3
"""Run orchestration (agentic / debate / consult / hybrid) on malware benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.paths import get_questions_path, get_report_path
from slms_mal.orchestration.agentic.pipeline import run_agentic
from slms_mal.orchestration.debate.loop import run_debate
from slms_mal.orchestration.consult.loop import run_consult
from slms_mal.orchestration.hybrid.pipeline import run_hybrid
from slms_mal.evaluation.metrics import compute_metrics
from slms_mal.evaluation.stratify import stratify_results
from slms_mal.evaluation.export import export_table_json
from slms_mal.config_loader import get_systems_config

def main() -> int:
    p = argparse.ArgumentParser(description="Run orchestration on malware benchmark")
    p.add_argument("--system", required=True, choices=["agentic", "debate", "consult", "hybrid"])
    p.add_argument("--model-a", default="Qwen3-4B", help="Primary model (agentic: single; debate/consult/hybrid: Agent A)")
    p.add_argument("--model-b", default="Foundation-Sec-8B", help="Second model (debate/consult/hybrid: Agent B / expert)")
    p.add_argument("--limit", type=int, default=0, help="Limit questions (0 = all)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs", help="Output directory")
    p.add_argument("--no-tools", action="store_true", help="Agentic/hybrid: disable tool search")
    p.add_argument("--rounds", type=int, default=None, help="Debate/consult rounds (default from config)")
    args = p.parse_args()

    cfg = get_systems_config()
    num_rounds = args.rounds or cfg.get("debate_rounds", 7)
    with_tools = not args.no_tools

    qpath = get_questions_path()
    if not qpath.exists():
        print("ERROR: questions.json not found. Run scripts/ensure_benchmark_data.py")
        return 1

    with open(qpath) as f:
        questions = json.load(f)
    if args.limit > 0:
        questions = questions[: args.limit]

    results: list[dict] = []
    for i, q in enumerate(questions):
        sha256 = q["sha256"]
        attack = q["attack"]
        question = q["question"]
        options = q["options"]
        correct = q["correct_options"]
        topic = q.get("topic", "")
        difficulty = q.get("difficulty", "easy")

        report_path = get_report_path(sha256, attack)
        if not report_path.exists():
            results.append({
                "prompt_id": i,
                "model": f"{args.system}_{args.model_a}",
                "predicted_options": None,
                "correct_options": correct,
                "topic": topic,
                "difficulty": difficulty,
                "attack": attack,
            })
            continue

        pred: list[str] | None = None
        try:
            if args.system == "agentic":
                pred, _ = run_agentic(sha256, attack, question, options, args.model_a, with_tools=with_tools)
            elif args.system == "debate":
                pred, _ = run_debate(question, options, args.model_a, args.model_b, num_rounds=num_rounds)
            elif args.system == "consult":
                pred, _ = run_consult(question, options, args.model_a, args.model_b, num_rounds=num_rounds)
            else:  # hybrid
                pred, _ = run_hybrid(
                    sha256, attack, question, options,
                    args.model_a, args.model_b,
                    num_rounds=num_rounds,
                    with_tools=with_tools,
                )
        except Exception as e:
            print(f"Q{i} error: {e}")
        results.append({
            "prompt_id": i,
            "model": f"{args.system}_{args.model_a}_{args.model_b}",
            "predicted_options": pred,
            "correct_options": correct,
            "topic": topic,
            "difficulty": difficulty,
            "attack": attack,
        })

    metrics = compute_metrics(results)
    model_label = f"{args.system}_{args.model_a}_{args.model_b}"
    print(f"System: {args.system} | Models: {args.model_a} + {args.model_b}")
    print(f"  correct_mc_count: {metrics['correct_mc_count']}")
    print(f"  weighted_overall_accuracy: {metrics['weighted_overall_accuracy']:.4f}")

    stratified = stratify_results(results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"{args.system}_{args.model_a.replace('-', '_')}_{args.model_b.replace('-', '_')}.json"
    export_table_json(stratified, out_file)
    print(f"Wrote {out_file}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
