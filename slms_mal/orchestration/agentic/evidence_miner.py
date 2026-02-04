"""Extract and score evidence snippets from chunks + enrichments + tool results."""
from __future__ import annotations

import re
from typing import Any

from ..state import OrchestrationState

def _score_snippet(snippet: str, question: str) -> float:
    """Simple relevance: overlap of non-stop words."""
    q_words = set(re.findall(r"\w+", question.lower()))
    s_words = set(re.findall(r"\w+", snippet.lower()))
    if not q_words:
        return 0.0
    overlap = len(q_words & s_words) / len(q_words)
    return min(1.0, overlap + 0.2 if len(snippet) > 100 else 0.1)

def run_evidence_miner(state: OrchestrationState, question: str, confidence_threshold: float = 0.3) -> OrchestrationState:
    """Build evidence_items from report_chunks, enrichments, tool_results; filter by confidence."""
    sources: list[str] = []
    sources.extend(state.report_chunks)
    sources.extend(state.enrichments)
    sources.extend(state.tool_results)
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for src in sources:
        # Split into paragraphs/sentences
        for part in re.split(r"\n\n+|\.[\s\n]", src):
            part = part.strip()[:2000]
            if len(part) < 30 or part in seen:
                continue
            seen.add(part)
            conf = _score_snippet(part, question)
            if conf >= confidence_threshold:
                items.append({"snippet": part, "confidence": conf})
    state.evidence_items = sorted(items, key=lambda x: -x["confidence"])[:30]
    return state
