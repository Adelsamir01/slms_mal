"""Shared helpers for the 12-sample case study (thesis Ch.4 / App. C)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .paths import PROJECT_ROOT

CASE_DIR = PROJECT_ROOT / "case_study"
INPUT_DIR = CASE_DIR / "input_data"
PROMPT_FILE = INPUT_DIR / "evaluation_prompt.txt"
NUM_SAMPLES = 12


class StubReport(ValueError):
    """The report file is still the download placeholder committed to the repo."""


def report_path(sample_id: int) -> Path:
    return INPUT_DIR / f"sample_{sample_id:02d}" / "hybrid_analysis_report.json"


def load_case_report(sample_id: int) -> dict[str, Any]:
    path = report_path(sample_id)
    with open(path) as f:
        report = json.load(f)
    if set(report) <= {"USAGE", "NOTE"}:
        raise StubReport(f"{path} is a placeholder; fetch the real report "
                         "(scripts/fetch_case_study_reports.py) before running the case study")
    return report


def load_prompt() -> str:
    return PROMPT_FILE.read_text()


def sample_ids(arg: str | None) -> list[int]:
    return [int(x) for x in arg.split(",")] if arg else list(range(1, NUM_SAMPLES + 1))
