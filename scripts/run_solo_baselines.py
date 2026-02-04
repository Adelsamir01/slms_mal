#!/usr/bin/env python3
"""Run solo-model baseline on malware benchmark (load questions, call inference, score)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.paths import get_questions_path, get_report_path
from slms_mal.models.inference import generate
from slms_mal.models.parsing import parse_correct_answers
from slms_mal.evaluation.metrics import compute_metrics, weighted_overall_accuracy
from slms_mal.evaluation.stratify import stratify_results
from slms_mal.evaluation.export import export_table_json

# Reuse benchmark prompt style (report in full for solo)
def build_solo_prompt(report_str: str, question: str, options: list[str]) -> str:
    opts = "\n".join(options) if isinstance(options, list) else options
    return f"""Given this detonation report: {report_str}.

Answer the following multi-choice question: {question}.

Options: {opts}.

You need to return the list of correct answers. Respond in a json with the following structure:
{{"correct_answers": ["A", "B", ...]}}
"""

def load_report(sha256: str, attack_type: str) -> str:
    path = get_report_path(sha256, attack_type)
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path) as f:
        return json.dumps(json.load(f))[:120_000]  # cap size

def main() -> int:
    p = argparse.ArgumentParser(description="Run solo baseline on malware benchmark")
    p.add_argument("--model", required=True, help="Model short name (e.g. Qwen3-4B)")
    p.add_argument("--limit", type=int, default=0, help="Limit questions (0 = all)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs", help="Output directory")
    p.add_argument("--truncate-report", action="store_true", help="Truncate report like benchmark")
    args = p.parse_args()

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

        try:
            report_str = load_report(sha256, attack)
        except FileNotFoundError:
            results.append({
                "prompt_id": i,
                "model": args.model,
                "predicted_options": None,
                "correct_options": correct,
                "topic": topic,
                "difficulty": difficulty,
                "attack": attack,
            })
            continue

        prompt = build_solo_prompt(report_str, question, options)
        try:
            raw = generate(args.model, prompt, max_new_tokens=512, temperature=0.0)
            pred = parse_correct_answers(raw)
        except Exception as e:
            print(f"Q{i} error: {e}")
            pred = None
        results.append({
            "prompt_id": i,
            "model": args.model,
            "predicted_options": pred,
            "correct_options": correct,
            "topic": topic,
            "difficulty": difficulty,
            "attack": attack,
        })

    metrics = compute_metrics(results)
    print(f"Model: {args.model}")
    print(f"  correct_mc_count: {metrics['correct_mc_count']}")
    print(f"  incorrect_mc_count: {metrics['incorrect_mc_count']}")
    print(f"  response_parsing_error_count: {metrics['response_parsing_error_count']}")
    print(f"  correct_mc_pct: {metrics['correct_mc_pct']:.4f}")
    print(f"  weighted_overall_accuracy: {metrics['weighted_overall_accuracy']:.4f}")

    stratified = stratify_results(results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"solo_{args.model.replace('-', '_')}.json"
    export_table_json(stratified, out_file)
    print(f"Wrote {out_file}")

    # Also write raw results for debugging
    results_file = args.out_dir / f"solo_{args.model.replace('-', '_')}_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
