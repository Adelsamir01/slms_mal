#!/usr/bin/env python3
"""Regenerate thesis Tables 4.1-4.6 and Appendix Table C.2 from run directories.

Each table is written to outputs/tables/ as Markdown and CSV with the reproduced value, the
published value (reference/published_results.yaml) and their difference side by side.
A run that does not exist is reported as "not run": published numbers are never copied into the
reproduced column. Runs are located by the names scripts/run_benchmark.py gives them
(`<system>__<model_a>[__<model_b>][__r<rounds>][__notools][__no-<component>]`); a name without the
round suffix and the same name with `__r7` are both accepted for 7-round systems.

  4.1  single-model baselines           solo__<model>
  4.2  orchestrated systems             agentic__<m>, {debate,consult,hybrid}__<m>__Foundation-Sec-8B
  4.3  debate partner selection         debate__<a>__<b> (either order)
  4.4  hybrid ablation                  hybrid__Qwen3-4B__Foundation-Sec-8B[__no-<component>]
  4.5  grounded frontier models         solo__<llm>, hybrid__<llm>__<llm> (or any hybrid__<llm>__*)
  4.6  cost and latency                 see scripts/cost_latency.py
  C.2  debate partner matrix            debate__<a>__<b>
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
sys.path.insert(0, str(ROOT / "scripts"))

import yaml  # noqa: E402

from slms_mal.evaluation.metrics import compute_metrics  # noqa: E402

REFERENCE = ROOT / "reference" / "published_results.yaml"
TIERS = ("easy", "medium", "hard", "overall")
PARTNER = "Foundation-Sec-8B"
NOT_RUN = "not run"


# ----------------------------------------------------------------------------- run lookup
def load_reference(path: Path = REFERENCE) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def run_exists(d: Path) -> bool:
    return (d / "predictions.jsonl").exists()


def find_run(runs_dir: Path, *names: str) -> Path | None:
    for n in names:
        d = Path(runs_dir) / n
        if run_exists(d):
            return d
    return None


def find_run_7(runs_dir: Path, base: str) -> Path | None:
    """A 7-round run with or without the explicit __r7 suffix."""
    return find_run(runs_dir, base, base + "__r7")


def run_records(run_dir: Path) -> list[dict[str, Any]]:
    with open(Path(run_dir) / "predictions.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_accuracy(run_dir: Path | None) -> dict[str, float] | None:
    """Exact-match accuracy in percent per tier + weighted overall, recomputed from predictions."""
    if run_dir is None:
        return None
    m = compute_metrics(run_records(run_dir))
    answered = m["correct_mc_count"] + m["incorrect_mc_count"]
    return {"easy": 100 * m["acc_easy"], "medium": 100 * m["acc_medium"], "hard": 100 * m["acc_hard"],
            "overall": 100 * m["weighted_overall_accuracy"], "n": m["n"],
            "answered": f"{answered}/{m['n']}",
            "overall_answered": 100 * m["weighted_overall_accuracy_answered"]}


# ----------------------------------------------------------------------------- table writing
def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def make_rows(items: list[tuple[str, dict[str, float] | None, dict[str, float] | None]],
              metrics: tuple[str, ...] = TIERS) -> tuple[list[str], list[list[str]]]:
    """items: (label, reproduced accuracies or None, published accuracies or None)."""
    header = ["configuration", "n", "answered"]
    for m in metrics:
        header += [f"{m} reproduced", f"{m} published", f"{m} diff"]
    if "overall" in metrics:
        header.append("overall (answered only)")
    rows = []
    for label, rep, pub in items:
        row = [label, str(rep.get("n", "")) if rep else NOT_RUN, str(rep.get("answered", "")) if rep else ""]
        for m in metrics:
            r = rep.get(m) if rep else None
            pv = pub.get(m) if pub else None
            row += [_fmt(r) if rep else NOT_RUN, _fmt(pv) if pv is not None else "—",
                    _fmt(r - pv) if (r is not None and pv is not None) else ""]
        if "overall" in metrics:
            row.append(_fmt(rep.get("overall_answered")) if rep else "")
        rows.append(row)
    return header, rows


def write_table(out_dir: Path, stem: str, title: str, header: list[str], rows: list[list[str]],
                note: str = "") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    lines = [f"# {title}", "", "Accuracy is exact match in percent over every question in the tier (n = 451/136/22 for a full "
             "run): parsing errors and failed questions count as wrong. `answered` = questions with a parsable "
             "answer; `overall (answered only)` leaves parsing errors out, as the benchmark's own "
             "`correct_mc_pct` does. `published` = reference/published_results.yaml; "
             f"`{NOT_RUN}` = no run directory found.", ""]
    if note:
        lines += [note, ""]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    path = out_dir / f"{stem}.md"
    path.write_text("\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------------- tables
def table_4_1(runs: Path, ref: dict[str, Any]) -> list:
    return [(m, run_accuracy(find_run(runs, f"solo__{m}")), pub) for m, pub in ref["table_4_1"].items()]


def table_4_2(runs: Path, ref: dict[str, Any]) -> list:
    items = []
    for system, models in ref["table_4_2"].items():
        for m, pub in models.items():
            if system == "agentic":
                d = find_run(runs, f"agentic__{m}")
                label = f"agentic {m}"
            else:
                d = find_run_7(runs, f"{system}__{m}__{PARTNER}")
                label = f"{system} {m} + {PARTNER}"
            items.append((label, run_accuracy(d), pub))
    return items


def debate_pair_run(runs: Path, a: str, b: str) -> Path | None:
    return find_run_7(runs, f"debate__{a}__{b}") or find_run_7(runs, f"debate__{b}__{a}")


def table_4_3(runs: Path, ref: dict[str, Any]) -> list:
    return [(f"{r['model_a']} + {r['model_b']}", run_accuracy(debate_pair_run(runs, r["model_a"], r["model_b"])),
             {"overall": r["overall"]}) for r in ref["table_4_3"]]


def table_4_4(runs: Path, ref: dict[str, Any]) -> list:
    base = f"hybrid__Qwen3-4B__{PARTNER}"
    items = []
    for comp, pub in ref["table_4_4"].items():
        if comp == "none":
            d, label = find_run_7(runs, base), "full hybrid"
        else:
            d = find_run(runs, f"{base}__no-{comp}", f"{base}__r7__no-{comp}")
            label = f"- {comp}"
        items.append((label, run_accuracy(d), pub))
    return items


def table_4_5(runs: Path, ref: dict[str, Any]) -> list:
    items = []
    for m, pub in ref["table_4_5"]["ungrounded"].items():
        items.append((f"ungrounded {m}", run_accuracy(find_run(runs, f"solo__{m}")), pub))
    for m, pub in ref["table_4_5"]["hybrid"].items():
        d = find_run_7(runs, f"hybrid__{m}__{m}")
        if d is None:
            cands = sorted(p for p in Path(runs).glob(f"hybrid__{m}__*") if run_exists(p) and "__no-" not in p.name)
            d = cands[0] if cands else None
        label = f"hybrid {m}" + (f" ({d.name})" if d else "")
        items.append((label, run_accuracy(d), pub))
    items.append(("SLM hybrid Qwen3-4B + Sec-8B", run_accuracy(find_run_7(runs, f"hybrid__Qwen3-4B__{PARTNER}")),
                  ref["table_4_2"]["hybrid"]["Qwen3-4B"]))
    return items


TABLE_4_6_RUNS = {
    "Gemini-3-Pro-Preview (API)": ["solo__Gemini-3-Pro-Preview"],
    "Claude-Opus-4.5 (API)": ["solo__Claude-Opus-4.5"],
    "GPT-5.2 (API)": ["solo__GPT-5.2"],
    "Qwen3-4B (local)": ["solo__Qwen3-4B"],
    "Agentic (Qwen3-4B)": ["agentic__Qwen3-4B"],
    "Debate (Qwen3-4B + Sec-8B)": [f"debate__Qwen3-4B__{PARTNER}", f"debate__Qwen3-4B__{PARTNER}__r7"],
    "Consult (Qwen3-4B + Sec-8B)": [f"consult__Qwen3-4B__{PARTNER}", f"consult__Qwen3-4B__{PARTNER}__r7"],
    "Hybrid (Qwen3-4B + Sec-8B)": [f"hybrid__Qwen3-4B__{PARTNER}", f"hybrid__Qwen3-4B__{PARTNER}__r7"],
}


def table_4_6(runs: Path, ref: dict[str, Any], price_lookup=None) -> tuple[list[str], list[list[str]]]:
    from cost_latency import run_cost

    header = ["system", "run", "latency s/q reproduced", "latency published", "cost USD/609 reproduced",
              "cost published", "cost status"]
    rows = []
    for label, names in TABLE_4_6_RUNS.items():
        pub = ref["table_4_6"].get(label, {})
        d = find_run(runs, *names)
        if d is None:
            rows.append([label, NOT_RUN, NOT_RUN, _fmt(pub.get("latency_s")), NOT_RUN, _fmt(pub.get("cost_usd")), ""])
            continue
        c = run_cost(d, price_lookup) if price_lookup else run_cost(d)
        rows.append([label, d.name, _fmt(c["latency_s_mean"]), _fmt(pub.get("latency_s")),
                     _fmt(c["cost_usd_per_609"]), _fmt(pub.get("cost_usd")), c["cost_status"]])
    return header, rows


def table_C2(runs: Path, ref: dict[str, Any], order: list[str] | None = None) -> tuple[list[str], list[list[str]]]:
    order = order or ref["table_C2"]["order"]
    pub_rows = ref["table_C2"]["rows"]
    header = ["Agent A \\ Agent B"] + order
    rows = []
    for i, a in enumerate(order):
        row = [a]
        for j, b in enumerate(order):
            if j < i:
                row.append("")
                continue
            acc = run_accuracy(debate_pair_run(runs, a, b))
            pv = None
            if a in pub_rows and j - i < len(pub_rows[a]):
                pv = pub_rows[a][j - i]
            rep = f"{acc['overall']:.2f} [{acc['answered']}]" if acc else NOT_RUN
            row.append(f"{rep} (pub {pv})" if pv is not None else rep)
        rows.append(row)
    return header, rows


def build_all(runs: Path, out: Path, ref: dict[str, Any]) -> list[Path]:
    written = []
    specs = [
        ("table_4_1_single_model", "Table 4.1 Single-model baselines", table_4_1, TIERS),
        ("table_4_2_orchestration", "Table 4.2 Orchestrated systems (7 rounds, partner Foundation-Sec-8B)", table_4_2, TIERS),
        ("table_4_3_partner_selection", "Table 4.3 Debate partner selection (7 rounds)", table_4_3, ("overall",)),
        ("table_4_4_hybrid_ablation", "Table 4.4 Hybrid ablation (Qwen3-4B + Foundation-Sec-8B)", table_4_4, TIERS),
        ("table_4_5_grounded_frontier", "Table 4.5 Grounded frontier models", table_4_5, ("easy", "hard", "overall")),
    ]
    for stem, title, fn, metrics in specs:
        header, rows = make_rows(fn(runs, ref), metrics)
        written.append(write_table(out, stem, title, header, rows))
    header, rows = table_4_6(runs, ref)
    written.append(write_table(out, "table_4_6_cost_latency", "Table 4.6 Cost and latency", header, rows,
                               "Costs use price_per_mtok from config/models.yaml; local inference has no API cost."))
    header, rows = table_C2(runs, ref)
    written.append(write_table(out, "table_C2_debate_matrix", "Table C.2 Debate partner matrix (overall %, 7 rounds)",
                               header, rows, "Each cell: reproduced [answered/total] (pub published)."))
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, default=ROOT / "outputs" / "runs")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "tables")
    p.add_argument("--reference", type=Path, default=REFERENCE)
    args = p.parse_args(argv)
    ref = load_reference(args.reference)
    for path in build_all(args.runs_dir, args.out_dir, ref):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
