#!/usr/bin/env python3
"""Check benchmark data: questions.json and hybrid-analysis reports. Init CyberSOCEval_data if needed."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# Add project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.paths import get_questions_path, get_hybrid_analysis_dir, get_benchmark_root

def main() -> int:
    root = get_benchmark_root()
    print(f"Benchmark root: {root}")
    if not root.exists():
        print("ERROR: PurpleLlama not found. Set PURPLE_LLAMA_PATH or clone into slms_mal/PurpleLlama.")
        return 1

    qpath = get_questions_path()
    if not qpath.exists():
        print(f"ERROR: Questions not found: {qpath}")
        return 1
    print(f"Questions: {qpath}")

    # CyberSOCEval_data: submodule or manual clone
    submodule = root / "CyberSOCEval_data"
    if not submodule.exists():
        print("CyberSOCEval_data missing. Clone it into PurpleLlama:")
        print("  cd PurpleLlama && git submodule update --init --recursive")
        print("  # or: git clone https://github.com/CrowdStrike/CyberSOCEval_data.git CyberSOCEval_data")
        try:
            os.chdir(root)
            subprocess.run(["git", "submodule", "update", "--init", "--recursive"], check=False)
        except Exception as e:
            print(f"  ({e})")
        if not submodule.exists():
            return 1

    ha_dir = get_hybrid_analysis_dir()
    if not ha_dir.exists():
        # Try symlink from submodule
        data_ha = submodule / "data" / "hybrid-analysis"
        if data_ha.exists():
            ha_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                ha_dir.symlink_to(data_ha.resolve())
                print(f"Symlinked hybrid-analysis -> {data_ha}")
            except OSError:
                print(f"Copy hybrid-analysis from {data_ha} to {ha_dir}")
        else:
            print(f"ERROR: hybrid-analysis not found at {ha_dir} or {data_ha}")
            return 1
    else:
        print(f"Hybrid analysis dir: {ha_dir}")

    # Sample: check first question has report
    import json
    with open(qpath) as f:
        questions = json.load(f)
    if questions:
        q = questions[0]
        sha, attack = q.get("sha256"), q.get("attack")
        report_path = ha_dir / attack / sha
        if report_path.exists():
            print(f"Sample report exists: {report_path}")
        else:
            print(f"WARN: Sample report missing: {report_path}")
    print("OK")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
