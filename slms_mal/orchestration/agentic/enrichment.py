"""Enrichment agent: deterministic ATT&CK context.

Thesis Ch.4: scan the ingested chunks for technique ids (T1059, T1204, ...) and for the
technique-indicative vocabulary; on a match, append the technique's ATT&CK description (STIX).
The trigger is pattern-based, so the same report always gets the same enrichment.
"""
from __future__ import annotations

import re
from typing import Any

from ...config_loader import cfg
from ...tools.mitre import TECHNIQUE_ID_RE, get_vocabulary, load_techniques, technique_text
from ..state import OrchestrationState


def find_triggers(chunks: list[str], vocabulary: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Technique ids in order of first appearance: explicit ids first, then vocabulary hits."""
    seen: set[str] = set()
    triggers: list[dict[str, Any]] = []
    for chunk in chunks:
        for m in TECHNIQUE_ID_RE.finditer(chunk):
            if m.group(0) not in seen:
                seen.add(m.group(0))
                triggers.append({"technique_id": m.group(0), "trigger": "id"})
    lowered = [c.lower() for c in chunks]
    for term, ids in vocabulary.items():
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])")
        if any(pat.search(c) for c in lowered):
            for tid in ids:
                if tid not in seen:
                    seen.add(tid)
                    triggers.append({"technique_id": tid, "trigger": "term", "term": term})
    return triggers


def run_enrichment(state: OrchestrationState, techniques: dict[str, dict[str, Any]] | None = None) -> OrchestrationState:
    techniques = techniques if techniques is not None else load_techniques()
    vocabulary, _ = get_vocabulary(techniques)
    cap = int(cfg("enrichment.max_descriptions", 20))
    for trig in find_triggers(state.report_chunks, vocabulary):
        if len(state.enrichments) >= cap:
            break
        text = technique_text(trig["technique_id"], techniques)
        trig["found"] = text is not None
        state.enrichment_triggers.append(trig)
        if text:
            state.enrichments.append(text)
    return state
