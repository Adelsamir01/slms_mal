#!/usr/bin/env python3
"""Table 4.6: latency (seconds per question) and estimated API cost per run.

For each run directory: mean `latency_s` per question, total input/output tokens from the per-call
`usage` records in predictions.jsonl, and cost = tokens x price_per_mtok from config/models.yaml.
Local (Hugging Face) models have no API cost ($0.00; hardware and energy are not included).
API models without a configured price are reported as "price not set" — no price is invented.
When any price is used, --price-date (the date the prices were read) is required and recorded.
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

from slms_mal.models.registry import get_model_spec  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_cost(run_dir: Path, price_lookup=None) -> dict[str, Any]:
    """Summarise one run. price_lookup(model) -> {input, output} USD per Mtok, or None (unknown);
    defaults to config/models.yaml. Returns a dict with latency, tokens, cost or a status string."""
    if price_lookup is None:
        price_lookup = default_price_lookup
    recs = _read_jsonl(Path(run_dir) / "predictions.jsonl")
    lat = [r["latency_s"] for r in recs if r.get("latency_s") is not None]
    tokens: dict[str, dict[str, int]] = {}
    for r in recs:
        for u in r.get("usage") or []:
            t = tokens.setdefault(u["model"], {"input": 0, "output": 0, "calls": 0, "backend": u.get("backend")})
            t["input"] += u.get("input_tokens") or 0
            t["output"] += u.get("output_tokens") or 0
            t["calls"] += 1
    cost = 0.0
    status = "ok"
    priced = False
    for model, t in tokens.items():
        if t.get("backend") == "hf":
            continue  # local inference: no API cost
        price = price_lookup(model)
        if not price or price.get("input") is None or price.get("output") is None:
            status = "price not set"
            continue
        priced = True
        cost += t["input"] / 1e6 * price["input"] + t["output"] / 1e6 * price["output"]
    return {
        "run": Path(run_dir).name,
        "questions": len(recs),
        "latency_s_mean": (sum(lat) / len(lat)) if lat else None,
        "tokens": tokens,
        "cost_usd": cost if status == "ok" else None,
        # Table 4.6 reports USD per 609 questions; a partial run is scaled linearly.
        "cost_usd_per_609": (cost * 609 / len(recs)) if status == "ok" and recs else None,
        "cost_status": status,
        "priced": priced,
    }


def default_price_lookup(model: str) -> dict[str, Any] | None:
    try:
        spec = get_model_spec(model)
    except KeyError:
        return None
    if spec.get("provider", "hf") == "hf":
        return {"input": 0.0, "output": 0.0}
    return spec.get("price_per_mtok")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--price-date", default=None, help="date the API prices in config/models.yaml were read")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "tables" / "table_4_6_cost_latency")
    args = p.parse_args(argv)

    rows = [run_cost(d) for d in args.run_dirs]
    if any(r["priced"] for r in rows) and not args.price_date:
        p.error("--price-date is required when API prices are used")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out.with_suffix(".json"), "w") as f:
        json.dump({"price_date": args.price_date, "rows": rows}, f, indent=2)
    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "questions", "latency_s_per_question", "cost_usd", "cost_usd_per_609", "cost_status"])
        for r in rows:
            w.writerow([r["run"], r["questions"],
                        f"{r['latency_s_mean']:.2f}" if r["latency_s_mean"] is not None else "",
                        f"{r['cost_usd']:.2f}" if r["cost_usd"] is not None else "",
                        f"{r['cost_usd_per_609']:.2f}" if r["cost_usd_per_609"] is not None else "", r["cost_status"]])
    for r in rows:
        lat = f"{r['latency_s_mean']:.2f}" if r["latency_s_mean"] is not None else "n/a"
        cost = f"${r['cost_usd']:.2f}" if r["cost_usd"] is not None else r["cost_status"]
        print(f"{r['run']}: {lat} s/question, cost {cost} over {r['questions']} questions")
    print(f"Wrote {args.out.with_suffix('.csv')} (price date: {args.price_date or 'n/a'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
