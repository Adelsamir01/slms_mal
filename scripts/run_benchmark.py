#!/usr/bin/env python3
"""Run one system on the CyberSecEval malware-analysis benchmark and write a run directory.

Examples
  python scripts/run_benchmark.py --system solo    --model-a Qwen3-4B
  python scripts/run_benchmark.py --system agentic --model-a Qwen3-4B [--no-tools]
  python scripts/run_benchmark.py --system debate  --model-a Qwen3-4B --model-b Foundation-Sec-8B --rounds 15
  python scripts/run_benchmark.py --system consult --model-a Qwen3-4B --model-b Foundation-Sec-8B
  python scripts/run_benchmark.py --system hybrid  --model-a Qwen3-4B --model-b Foundation-Sec-8B [--ablate verifier]

Output: outputs/runs/<run name>/{run_meta.json, predictions.jsonl, traces.jsonl, metrics.json}.
Interrupted runs resume where they stopped.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.benchmark import load_questions  # noqa: E402
from slms_mal.config_loader import cfg  # noqa: E402
from slms_mal.determinism import set_global_seed  # noqa: E402
from slms_mal.models.inference import loaded_model_info, usage_scope  # noqa: E402
from slms_mal.orchestration.hybrid.pipeline import ABLATIONS  # noqa: E402
from slms_mal.paths import get_questions_path  # noqa: E402
from slms_mal.runio import RunWriter, base_record, model_specs, now  # noqa: E402
from slms_mal.systems import SYSTEMS, run_question  # noqa: E402


def run_name(args: argparse.Namespace) -> str:
    parts = [args.system, args.model_a]
    if args.system in ("debate", "consult", "hybrid"):
        parts.append(args.model_b)
    if args.rounds:
        parts.append(f"r{args.rounds}")
    if args.no_tools:
        parts.append("notools")
    for a in sorted(args.ablate or []):
        parts.append(f"no-{a}")
    return "__".join(parts)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, choices=SYSTEMS)
    p.add_argument("--model-a", required=True, help="solo/agentic model; debate/hybrid Agent A; consult tested agent")
    p.add_argument("--model-b", default=None, help="debate/hybrid Agent B; consult expert")
    p.add_argument("--rounds", type=int, default=None, help="debate/consult/hybrid rounds (default: config)")
    p.add_argument("--no-tools", action="store_true", help="agentic/hybrid: disable tool search")
    p.add_argument("--ablate", action="append", choices=ABLATIONS, help="hybrid component to remove (repeatable)")
    p.add_argument("--limit", type=int, default=0, help="first N questions only (0 = all 609)")
    p.add_argument("--ids", type=str, default=None, help="comma-separated prompt ids to run")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "runs")
    p.add_argument("--name", default=None, help="run directory name (default derived from the arguments)")
    p.add_argument("--fail-fast", action="store_true", help="stop on the first exception instead of recording it")
    args = p.parse_args(argv)

    if args.system in ("debate", "consult", "hybrid") and not args.model_b:
        p.error(f"--system {args.system} needs --model-b")
    if args.ablate and args.system != "hybrid":
        p.error("--ablate applies to --system hybrid only")
    if not get_questions_path().exists():
        print("ERROR: questions.json not found. Run scripts/ensure_benchmark_data.py")
        return 1

    seed = int(cfg("seed", 1234))
    set_global_seed(seed)
    ids = [int(x) for x in args.ids.split(",")] if args.ids else None
    questions = load_questions(limit=args.limit, ids=ids)
    name = args.name or run_name(args)
    label = name
    writer = RunWriter(args.out_dir / name, {
        "run_name": name, "system": args.system, "model_a": args.model_a, "model_b": args.model_b,
        "rounds": args.rounds or (cfg("debate.rounds") if args.system in ("debate", "hybrid") else
                                  cfg("consult.rounds") if args.system == "consult" else None),
        "with_tools": not args.no_tools, "ablate": sorted(args.ablate or []), "seed": seed,
        "limit": args.limit, "ids": ids, "models": model_specs([args.model_a, args.model_b]),
    })
    todo = [q for q in questions if q["prompt_id"] not in writer.done]
    print(f"{name}: {len(todo)} to run ({len(writer.done)} already done) -> {writer.dir}")

    for n, q in enumerate(todo, 1):
        rec = base_record(q, label)
        trace = None
        t0 = now()
        with usage_scope() as usage:
            try:
                out = run_question(args.system, q, model_a=args.model_a, model_b=args.model_b, rounds=args.rounds,
                                   ablate=tuple(args.ablate or ()), with_tools=not args.no_tools)
                rec["predicted_options"] = out["predicted_options"]
                trace = out["trace"]
            except Exception as e:  # recorded as a parsing error, never silently dropped
                if args.fail_fast:
                    raise
                rec["predicted_options"] = None
                rec["error"] = f"{type(e).__name__}: {e}"
                trace = {"error": traceback.format_exc()}
        rec["latency_s"] = round(now() - t0, 3)
        rec["usage"] = usage.as_records()
        writer.write(rec, trace)
        if n % 10 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}")

    metrics = writer.finish({"loaded_models": loaded_model_info()})
    o = metrics["overall"]
    print(f"{name}: exact match easy {o['acc_easy']:.4f} medium {o['acc_medium']:.4f} hard {o['acc_hard']:.4f} "
          f"weighted overall {o['weighted_overall_accuracy']:.4f} (parse errors {o['response_parsing_error_count']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
