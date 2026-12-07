#!/usr/bin/env python3
"""Fetch and check the benchmark data at pinned commits.

* PurpleLlama (git submodule of this repo, pinned by the superproject) -> questions.json
* CyberSOCEval_data (Hybrid Analysis reports). PurpleLlama's .gitmodules lists it, but the pinned
  PurpleLlama commit has no gitlink for it, so `git submodule update --recursive` does not fetch it.
  This script clones it into PurpleLlama/CyberSOCEval_data at CYBERSOCEVAL_COMMIT.
* Checks the counts the paper relies on: 609 questions = 451 easy / 136 medium / 22 hard, and that
  every question's report exists.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.paths import get_benchmark_root, get_hybrid_analysis_dir, get_questions_path, get_report_path  # noqa: E402

CYBERSOCEVAL_URL = "https://github.com/CrowdStrike/CyberSOCEval_data"
# Commit checked out on 2026-12-07 (HEAD of main, dated 2025-09-22).
CYBERSOCEVAL_COMMIT = "ce7daa5bc7da51559ca97476d2277be02631783e"


def run(cmd: list[str], cwd: Path | None = None) -> int:
    print("+", " ".join(cmd))
    return subprocess.run(cmd, cwd=cwd).returncode


def main() -> int:
    root = get_benchmark_root()
    if not (root / "CybersecurityBenchmarks").exists():
        if root == ROOT / "PurpleLlama":
            run(["git", "submodule", "update", "--init", "PurpleLlama"], cwd=ROOT)
        if not (root / "CybersecurityBenchmarks").exists():
            print(f"ERROR: PurpleLlama not found at {root}. Set PURPLE_LLAMA_PATH or init the submodule.")
            return 1
    data = root / "CyberSOCEval_data"
    if not (data / ".git").exists():
        if run(["git", "clone", CYBERSOCEVAL_URL, str(data)]) != 0:
            return 1
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=data, capture_output=True, text=True).stdout.strip()
    if head != CYBERSOCEVAL_COMMIT:
        if run(["git", "fetch", "origin", CYBERSOCEVAL_COMMIT], cwd=data) != 0 or \
                run(["git", "checkout", "--detach", CYBERSOCEVAL_COMMIT], cwd=data) != 0:
            print(f"ERROR: could not check out CyberSOCEval_data {CYBERSOCEVAL_COMMIT}")
            return 1

    ha_dir = get_hybrid_analysis_dir()
    if not ha_dir.exists():
        target = data / "data" / "hybrid-analysis"
        if ha_dir.is_symlink():
            ha_dir.unlink()
        ha_dir.symlink_to(Path("../../../../CyberSOCEval_data/data/hybrid-analysis"))
        if not ha_dir.exists():
            print(f"ERROR: {ha_dir} does not resolve to {target}")
            return 1

    qpath = get_questions_path()
    with open(qpath) as f:
        questions = json.load(f)
    tiers = Counter(q["difficulty"] for q in questions)
    missing = [q for q in questions if not get_report_path(q["sha256"], q["attack"]).exists()]
    print(f"questions: {len(questions)} {dict(tiers)}")
    print(f"reports missing: {len(missing)}")
    ok = len(questions) == 609 and tiers == Counter(easy=451, medium=136, hard=22) and not missing
    print("OK" if ok else "ERROR: benchmark data does not match the paper's split")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
