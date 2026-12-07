#!/usr/bin/env python3
"""Regenerate thesis Figures 4.3-4.5 from run directories (real runs only).

  4.3  agentic tool ablation: solo__<m>, agentic__<m>__notools, agentic__<m>   (overall accuracy)
  4.4  debate accuracy by round (Easy and Hard): a 15-round debate run per model,
       debate__<m>__Foundation-Sec-8B__r15 (per-round answers from traces.jsonl)
  4.5  consult experts: solo__<m>, consult__<m>__<expert> for config consult_experts
       (general / cyber_8b / cyber_70b)
Models: config `representative_slms`. A figure whose inputs are missing is skipped with the command
that would produce them; the script exits non-zero if no figure could be drawn.
--overlay-published adds the published values (reference/published_results.yaml) as hollow markers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from slms_mal.config_loader import cfg  # noqa: E402

import make_tables as mt  # noqa: E402

PARTNER = "Foundation-Sec-8B"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _missing(cmds: list[str]) -> None:
    print("  missing runs; produce them with:")
    for c in cmds:
        print(f"    python scripts/run_benchmark.py {c}")


def _bars(ax, models: list[str], series: dict[str, list[float | None]], published: dict[str, dict[str, float]] | None):
    width = 0.8 / len(series)
    for k, (name, vals) in enumerate(series.items()):
        xs = [i + (k - (len(series) - 1) / 2) * width for i in range(len(models))]
        ax.bar([x for x, v in zip(xs, vals) if v is not None], [v for v in vals if v is not None], width, label=name)
        if published and name in published:
            pv = [published[name].get(m) for m in models]
            ax.scatter([x for x, v in zip(xs, pv) if v is not None], [v for v in pv if v is not None],
                       facecolors="none", edgecolors="black", zorder=3,
                       label="published" if k == 0 else None)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=15)
    ax.set_ylabel("Overall accuracy (%)")
    ax.legend(fontsize=8)


def figure_4_3(runs: Path, out: Path, models: list[str], ref: dict[str, Any] | None) -> bool:
    names = {"Single baseline": "solo__{m}", "Agentic (no tools)": "agentic__{m}__notools", "Agentic (with tools)": "agentic__{m}"}
    series, missing = {}, []
    for label, pat in names.items():
        vals = []
        for m in models:
            acc = mt.run_accuracy(mt.find_run(runs, pat.format(m=m)))
            if acc is None:
                sysname = pat.split("__")[0]
                missing.append(f"--system {sysname} --model-a {m}" + (" --no-tools" if "notools" in pat else ""))
            vals.append(acc["overall"] if acc else None)
        series[label] = vals
    if missing:
        _missing(missing)
    if all(v is None for vals in series.values() for v in vals):
        return False
    published = None
    if ref:
        f = ref["figure_4_3"]
        published = {"Single baseline": f["single"], "Agentic (no tools)": f["agentic_notools"],
                     "Agentic (with tools)": f["agentic_tools"]}
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4))
    _bars(ax, models, series, published)
    ax.set_title("Figure 4.3 Agentic tool-use ablation")
    fig.tight_layout()
    fig.savefig(out / "figure_4_3_agentic_ablation.png", dpi=150)
    plt.close(fig)
    return True


def figure_4_4(runs: Path, out: Path, models: list[str], ref: dict[str, Any] | None, rounds_run: int) -> bool:
    from debate_rounds import rounds_table

    data, missing = {}, []
    for m in models:
        d = mt.find_run(runs, f"debate__{m}__{PARTNER}__r{rounds_run}")
        if d is None:
            missing.append(f"--system debate --model-a {m} --model-b {PARTNER} --rounds {rounds_run}")
            continue
        rows = [r for r in rounds_table(d) if r["series"] == "adjudicated"]
        if rows:
            data[m] = rows
    if missing:
        _missing(missing)
    if not data:
        return False
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, tier in zip(axes, ("hard", "easy")):
        for m, rows in data.items():
            line = ax.plot([r["round"] for r in rows], [r[tier] for r in rows], marker="o", label=m)[0]
            if ref:
                f = ref["figure_4_4"]
                pv = f[tier].get(m)
                if pv:
                    ax.scatter(f["rounds"], pv, facecolors="none", edgecolors=line.get_color())
        ax.set_title(f"{tier.capitalize()} questions")
        ax.set_xlabel("Debate rounds")
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 4.4 Debate accuracy by round count" + (" (hollow = published)" if ref else ""))
    fig.tight_layout()
    fig.savefig(out / "figure_4_4_debate_rounds.png", dpi=150)
    plt.close(fig)
    return True


def figure_4_5(runs: Path, out: Path, models: list[str], ref: dict[str, Any] | None) -> bool:
    experts = cfg("consult_experts", {}) or {}
    labels = {"general": "Consult (general LLM)", "cyber_8b": "Consult (cyber 8B)", "cyber_70b": "Consult (cyber 70B)"}
    series: dict[str, list[float | None]] = {"Single baseline": []}
    missing = []
    for m in models:
        acc = mt.run_accuracy(mt.find_run(runs, f"solo__{m}"))
        series["Single baseline"].append(acc["overall"] if acc else None)
        if acc is None:
            missing.append(f"--system solo --model-a {m}")
    for key, label in labels.items():
        expert = experts.get(key)
        vals = []
        for m in models:
            acc = mt.run_accuracy(mt.find_run_7(runs, f"consult__{m}__{expert}")) if expert else None
            if acc is None:
                missing.append(f"--system consult --model-a {m} --model-b {expert or '<set consult_experts.' + key + '>'}")
            vals.append(acc["overall"] if acc else None)
        series[label] = vals
    if missing:
        _missing(missing)
    if all(v is None for k, vals in series.items() if k != "Single baseline" for v in vals):
        return False
    published = None
    if ref:
        f = ref["figure_4_5"]
        published = {"Single baseline": f["single"], **{labels[k]: f[k] for k in labels}}
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 4))
    _bars(ax, models, series, published)
    ax.set_title("Figure 4.5 Consultation expert comparison")
    fig.tight_layout()
    fig.savefig(out / "figure_4_5_consult_experts.png", dpi=150)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, default=ROOT / "outputs" / "runs")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "figures")
    p.add_argument("--debate-rounds-run", type=int, default=15, help="rounds of the debate runs used for Fig 4.4")
    p.add_argument("--overlay-published", action="store_true")
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    models = list(cfg("representative_slms", []))
    ref = mt.load_reference() if args.overlay_published else None
    drawn = 0
    for name, fn in (("4.3", lambda: figure_4_3(args.runs_dir, args.out_dir, models, ref)),
                     ("4.4", lambda: figure_4_4(args.runs_dir, args.out_dir, models, ref, args.debate_rounds_run)),
                     ("4.5", lambda: figure_4_5(args.runs_dir, args.out_dir, models, ref))):
        print(f"Figure {name}:")
        ok = fn()
        print(f"  {'written to ' + str(args.out_dir) if ok else 'skipped (no input runs)'}")
        drawn += ok
    return 0 if drawn else 1

if __name__ == "__main__":
    raise SystemExit(main())
