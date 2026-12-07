#!/usr/bin/env python3
"""Appendix Table C.2 / Table 4.3: all-pairs debate matrix (7 rounds).

Runs every upper-triangle pair (diagonal = self-debate included) of config `debate_matrix_models`
through scripts/run_benchmark.py (one run directory per pair, resumable), then writes the matrix
to outputs/tables/table_C2_debate_matrix.{md,csv} via scripts/make_tables.py.

  python scripts/run_debate_matrix.py --dry-run           # print the 91 commands
  python scripts/run_debate_matrix.py --pairs Qwen3-4B:Foundation-Sec-8B,Qwen3-4B:Qwen3-4B
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from slms_mal.config_loader import cfg  # noqa: E402


def all_pairs(models: list[str]) -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(models) for b in models[i:]]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--pairs", type=str, default=None, help="comma-separated A:B pairs (default: all)")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "outputs" / "runs")
    p.add_argument("--tables-dir", type=Path, default=ROOT / "outputs" / "tables")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    models = list(cfg("debate_matrix_models", []))
    pairs = [tuple(x.split(":", 1)) for x in args.pairs.split(",")] if args.pairs else all_pairs(models)
    failures = 0
    for a, b in pairs:
        cmd = ["--system", "debate", "--model-a", a, "--model-b", b, "--rounds", str(args.rounds),
               "--out-dir", str(args.runs_dir)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        print("python scripts/run_benchmark.py " + " ".join(cmd))
        if args.dry_run:
            continue
        from run_benchmark import main as run_main

        try:
            failures += run_main(cmd) != 0
        except Exception as e:  # keep going: one failing pair should not stop the matrix
            print(f"  pair {a} + {b} failed: {type(e).__name__}: {e}")
            failures += 1
    if args.dry_run:
        print(f"{len(pairs)} pairs")
        return 0
    import make_tables

    ref = make_tables.load_reference()
    order = models if not args.pairs else None
    header, rows = make_tables.table_C2(args.runs_dir, ref, order)
    path = make_tables.write_table(args.tables_dir, "table_C2_debate_matrix",
                                   "Table C.2 Debate partner matrix (overall %, 7 rounds)", header, rows,
                                   "Each cell: reproduced (pub published).")
    print(f"Wrote {path}; {failures} pair(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
