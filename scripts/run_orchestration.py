#!/usr/bin/env python3
"""Orchestrated systems (Table 4.2). Thin wrapper around run_benchmark.py (same arguments)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_benchmark import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
