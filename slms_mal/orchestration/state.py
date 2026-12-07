"""Shared state for the agentic and hybrid pipelines. Every intermediate artefact is kept here so a
final answer can be traced back to chunks, enrichments and tool outputs."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class OrchestrationState:
    sha256: str = ""
    attack_type: str = ""
    report_raw: dict[str, Any] | None = None
    report_path: str = ""
    report_chunks: list[str] = field(default_factory=list)
    chunk_meta: list[dict[str, Any]] = field(default_factory=list)        # [{section, index}]
    enrichments: list[str] = field(default_factory=list)                 # technique descriptions
    enrichment_triggers: list[dict[str, Any]] = field(default_factory=list)  # [{technique_id, trigger, term?}]
    tool_commands: list[dict[str, Any]] = field(default_factory=list)    # [{argv, status, returncode, ...}]
    tool_results: list[str] = field(default_factory=list)
    evidence_candidates: int = 0
    evidence_items: list[dict[str, Any]] = field(default_factory=list)   # [{snippet, confidence, source}]
    evidence_fallback_used: bool = False
    final_answer: list[str] | None = field(default_factory=list)  # None = no parsable answer
    rationale: str = ""
    verification: dict[str, Any] = field(default_factory=dict)

    def trace(self) -> dict[str, Any]:
        """Serialisable trace without the raw report (the report is referenced by path)."""
        d = asdict(self)
        d.pop("report_raw", None)
        return d
