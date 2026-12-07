#!/usr/bin/env python3
"""Bootstrap standard errors (thesis Ch.4: 1,000 resamples; values after ± are bootstrap SEs).

For each run: resample the run's questions with replacement (plain resampling of all questions, as
the thesis describes; not stratified by tier), recompute the weighted overall accuracy
(451*Easy + 136*Medium + 22*Hard)/609 with slms_mal.evaluation.metrics.compute_metrics, and report
the point estimate, the bootstrap SE (standard deviation of the resampled values, ddof=1) and a 95%
percentile interval.

Empty tiers: a resample can contain no Hard question (22 of 609). compute_metrics then uses 0 for
that tier's accuracy, which biases that resample downwards. Such resamples are kept (not redrawn)
and their count is reported as `resamples_missing_a_tier` so the effect is visible.

--compare A B: paired bootstrap of overall(A) - overall(B) using the same resampled question ids
for both runs (only questions present in both runs are used).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.config_loader import cfg  # noqa: E402
from slms_mal.evaluation.metrics import compute_metrics  # noqa: E402


def load_predictions(run_dir: Path) -> list[dict[str, Any]]:
    with open(Path(run_dir) / "predictions.jsonl") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    return sorted(recs, key=lambda r: r["prompt_id"])


def _overall(recs: list[dict[str, Any]]) -> float:
    return 100 * compute_metrics(recs)["weighted_overall_accuracy"]


def _missing_tier(recs: list[dict[str, Any]]) -> bool:
    return len({r.get("difficulty", "easy") for r in recs}) < 3


def bootstrap(recs: list[dict[str, Any]], resamples: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(recs)
    vals, missing = [], 0
    for _ in range(resamples):
        sample = [recs[i] for i in rng.integers(0, n, n)]
        missing += _missing_tier(sample)
        vals.append(_overall(sample))
    arr = np.array(vals)
    return {"n_questions": n, "overall": _overall(recs), "bootstrap_mean": float(arr.mean()),
            "se": float(arr.std(ddof=1)), "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "resamples": resamples, "seed": seed, "resamples_missing_a_tier": missing}


def paired(recs_a: list[dict[str, Any]], recs_b: list[dict[str, Any]], resamples: int, seed: int) -> dict[str, Any]:
    a = {r["prompt_id"]: r for r in recs_a}
    b = {r["prompt_id"]: r for r in recs_b}
    ids = sorted(set(a) & set(b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(resamples):
        pick = [ids[i] for i in rng.integers(0, len(ids), len(ids))]
        diffs.append(_overall([a[i] for i in pick]) - _overall([b[i] for i in pick]))
    arr = np.array(diffs)
    return {"n_common_questions": len(ids),
            "difference": _overall([a[i] for i in ids]) - _overall([b[i] for i in ids]),
            "se": float(arr.std(ddof=1)), "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "share_resamples_a_better": float((arr > 0).mean()), "resamples": resamples, "seed": seed}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="*", type=Path)
    p.add_argument("--compare", nargs=2, type=Path, metavar=("RUN_A", "RUN_B"))
    p.add_argument("--resamples", type=int, default=None, help="default: config bootstrap.resamples (1000)")
    p.add_argument("--seed", type=int, default=None, help="default: config bootstrap.seed")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "tables" / "bootstrap.json")
    args = p.parse_args(argv)
    if not args.run_dirs and not args.compare:
        p.error("give run directories and/or --compare A B")
    resamples = args.resamples or int(cfg("bootstrap.resamples", 1000))
    seed = int(cfg("bootstrap.seed", 1234) if args.seed is None else args.seed)
    result: dict[str, Any] = {"runs": {}}
    for d in args.run_dirs:
        r = bootstrap(load_predictions(d), resamples, seed)
        result["runs"][d.name] = r
        print(f"{d.name}: {r['overall']:.2f}% ± {r['se']:.2f} (SE), 95% CI [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}], "
              f"n={r['n_questions']}, resamples missing a tier: {r['resamples_missing_a_tier']}")
    if args.compare:
        a, b = args.compare
        r = paired(load_predictions(a), load_predictions(b), resamples, seed)
        result["compare"] = {"a": a.name, "b": b.name, **r}
        print(f"{a.name} - {b.name}: {r['difference']:+.2f} pp ± {r['se']:.2f}, 95% CI "
              f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}], A better in {100 * r['share_resamples_a_better']:.1f}% of resamples")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
