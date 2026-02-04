#!/usr/bin/env python3
"""Plot figures from exported JSON (Table 2 style: agentic ablation, debate rounds, consult)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def main() -> int:
    p = argparse.ArgumentParser(description="Plot figures from export JSON")
    p.add_argument("--input-dir", type=Path, default=ROOT / "outputs", help="Directory with exported JSON")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "figures", help="Output directory for plots")
    args = p.parse_args()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib/numpy required for plotting. Install: pip install matplotlib numpy")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    input_dir = args.input_dir
    if not input_dir.exists():
        print(f"No input dir: {input_dir}. Run run_solo_baselines.py / run_orchestration.py first.")
        return 1

    # Collect all JSON files
    jsons = list(input_dir.glob("*.json"))
    jsons = [j for j in jsons if not j.name.endswith("_results.json")]
    if not jsons:
        print("No export JSON found.")
        return 1

    # Build a simple summary: model/system -> weighted_overall_accuracy
    rows: list[tuple[str, float]] = []
    for j in jsons:
        with open(j) as f:
            data = json.load(f)
        for model_key, stats in data.items():
            if isinstance(stats, dict) and "stat_per_model" in stats:
                base = stats["stat_per_model"]
                acc = base.get("weighted_overall_accuracy", base.get("correct_mc_pct", 0))
                rows.append((model_key, float(acc)))

    if not rows:
        print("No stat_per_model found in JSON.")
        return 0

    labels = [r[0][:20] for r in rows]
    vals = [r[1] * 100 for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 0.4), 5))
    ax.bar(x, vals, color="steelblue", edgecolor="navy")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Weighted overall accuracy (%)")
    ax.set_title("Malware analysis: model / orchestration accuracy")
    fig.tight_layout()
    out = args.out_dir / "accuracy_summary.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
