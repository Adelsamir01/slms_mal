"""Shared state for agentic and hybrid pipelines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

@dataclass
class OrchestrationState:
    """State passed through agentic/hybrid stages."""
    sha256: str = ""
    attack_type: str = ""
    report_raw: dict[str, Any] | None = None
    report_chunks: list[str] = field(default_factory=list)
    enrichments: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)
    evidence_items: list[dict[str, Any]] = field(default_factory=list)  # [{snippet, confidence}, ...]
    final_answer: list[str] = field(default_factory=list)  # option letters
    rationale: str = ""
