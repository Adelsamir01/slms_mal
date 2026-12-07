"""Evidence miner: score candidate snippets by semantic relevance to the question.

Thesis Ch.4: tau_i = cosine(embed(snippet), embed(question)) with all-MiniLM-L6-v2; keep tau > 0.65.
Candidates (the bundle B): every report chunk, every enrichment description, every tool output
(tool outputs longer than one chunk are split on line boundaries into ~chunk-sized pieces).
"""
from __future__ import annotations

from typing import Any

from ...config_loader import cfg
from ...tools.embeddings import Embedder, cosine_matrix, get_embedder
from ..state import OrchestrationState

_TOOL_PIECE_CHARS = 2000  # ~512 MiniLM tokens of JSON-ish text


def _split_tool_output(text: str) -> list[str]:
    pieces, buf, size = [], [], 0
    for line in text.splitlines():
        if size + len(line) > _TOOL_PIECE_CHARS and buf:
            pieces.append("\n".join(buf))
            buf, size = [], 0
        buf.append(line[:_TOOL_PIECE_CHARS])
        size += len(line) + 1
    if buf:
        pieces.append("\n".join(buf))
    return [p for p in pieces if p.strip()]


def candidate_snippets(state: OrchestrationState) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(text: str, source: str) -> None:
        text = text.strip()
        if text and text not in seen:
            seen.add(text)
            cands.append({"snippet": text, "source": source})

    for i, chunk in enumerate(state.report_chunks):
        meta = state.chunk_meta[i] if i < len(state.chunk_meta) else {}
        add(chunk, f"chunk:{meta.get('section', '?')}:{meta.get('index', i)}")
    for i, e in enumerate(state.enrichments):
        add(e, f"enrichment:{i}")
    for i, t in enumerate(state.tool_results):
        for j, piece in enumerate(_split_tool_output(t)):
            add(piece, f"tool:{i}:{j}")
    return cands


def run_evidence_miner(
    state: OrchestrationState,
    question: str,
    confidence_threshold: float | None = None,
    *,
    embedder: Embedder | None = None,
) -> OrchestrationState:
    threshold = float(cfg("evidence.confidence_threshold", 0.65) if confidence_threshold is None
                      else confidence_threshold)
    max_items = int(cfg("evidence.max_items", 30))
    embedder = embedder or get_embedder()
    cands = candidate_snippets(state)
    state.evidence_candidates = len(cands)
    if not cands:
        return state
    q = embedder.encode([question])
    s = embedder.encode([c["snippet"] for c in cands])
    taus = cosine_matrix(s, q)[:, 0]
    for c, tau in zip(cands, taus):
        c["confidence"] = float(tau)
    ranked = sorted(cands, key=lambda c: -c["confidence"])
    kept = [c for c in ranked if c["confidence"] > threshold][:max_items]
    if not kept and cfg("evidence.empty_bundle", "keep_empty") == "top_k":
        kept = ranked[: int(cfg("evidence.empty_bundle_top_k", 5))]
        state.evidence_fallback_used = True
    state.evidence_items = kept
    return state
