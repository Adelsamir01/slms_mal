#!/usr/bin/env python3
"""Single-model baseline (Table 4.1). Thin wrapper: run_benchmark.py --system solo --model-a MODEL."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_benchmark import main  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    args = ["--model-a" if a == "--model" else a for a in args]
    raise SystemExit(main(["--system", "solo"] + args))
