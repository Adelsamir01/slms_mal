#!/usr/bin/env python3
"""Figure 4.4 data: debate accuracy by round count, from one long debate (or hybrid) run.

A debate run with early_stop_on_agreement: false stores the adjudicated answer after every round
(trace["answer_by_round"]), so a single 15-round run gives the accuracy for every round count in
config debate.sweep_rounds. Two series are reported per round:
  adjudicated  the debate answer if the debate had stopped after that round
  agent_a      Agent A's own answer in that round (round 1 = Agent A's independent answer,
               which is the single-model baseline the thesis says round 1 equals)
Output: outputs/tables/debate_rounds__<run>.{csv,json}
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.config_loader import cfg  # noqa: E402
from slms_mal.evaluation.metrics import compute_metrics  # noqa: E402


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _debate_trace(trace: dict[str, Any]) -> dict[str, Any] | None:
    """The debate part of a trace (hybrid traces nest it under 'debate')."""
    if "answer_by_round" in trace:
        return trace
    d = trace.get("debate")
    return d if isinstance(d, dict) and "answer_by_round" in d else None


def rounds_table(run_dir: Path, rounds: list[int] | None = None) -> list[dict[str, Any]]:
    run_dir = Path(run_dir)
    rounds = rounds or list(cfg("debate.sweep_rounds", [1, 3, 5, 7, 10, 12, 15]))
    preds = {r["prompt_id"]: r for r in _jsonl(run_dir / "predictions.jsonl")}
    traces = {t["prompt_id"]: t["trace"] for t in _jsonl(run_dir / "traces.jsonl")}
    out = []
    for rnd in rounds:
        for series in ("adjudicated", "agent_a"):
            recs, covered = [], 0
            for pid, rec in preds.items():
                dt = _debate_trace(traces.get(pid) or {})
                pred = None
                if dt is not None:
                    if series == "adjudicated":
                        abr = {int(k): v for k, v in dt["answer_by_round"].items()}
                        if rnd in abr:
                            covered += 1
                            pred = abr[rnd]
                    else:
                        turn = next((t for t in dt.get("turns", []) if t["round"] == rnd and t["agent"] == "A"), None)
                        if turn is not None:
                            covered += 1
                            pred = turn.get("answer")
                recs.append({"predicted_options": pred, "correct_options": rec["correct_options"],
                             "difficulty": rec.get("difficulty", "easy")})
            if covered == 0:
                continue  # the run did not reach this round
            m = compute_metrics(recs)
            out.append({"round": rnd, "series": series, "questions": len(recs), "covered": covered,
                        "easy": 100 * m["acc_easy"], "medium": 100 * m["acc_medium"], "hard": 100 * m["acc_hard"],
                        "overall": 100 * m["weighted_overall_accuracy"]})
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="e.g. outputs/runs/debate__Qwen3-4B__Foundation-Sec-8B__r15")
    p.add_argument("--rounds", type=str, default=None, help="comma-separated rounds (default: config debate.sweep_rounds)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "tables")
    args = p.parse_args(argv)
    rounds = [int(x) for x in args.rounds.split(",")] if args.rounds else None
    rows = rounds_table(args.run_dir, rounds)
    if not rows:
        print(f"No per-round answers in {args.run_dir}/traces.jsonl (is it a debate/hybrid run?)")
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"debate_rounds__{args.run_dir.name}"
    with open(stem.with_suffix(".json"), "w") as f:
        json.dump(rows, f, indent=2)
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"round {r['round']:>2} {r['series']:<11} easy {r['easy']:6.2f} medium {r['medium']:6.2f} "
              f"hard {r['hard']:6.2f} overall {r['overall']:6.2f}")
    print(f"Wrote {stem.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
