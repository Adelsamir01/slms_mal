"""Export results to JSON for tables and figures."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

def export_table_json(
    stratified: dict[str, Any],
    path: str | Path,
) -> None:
    """Write stratified stats to JSON (for Table 1/2/3 and figures)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(stratified, f, indent=2)
