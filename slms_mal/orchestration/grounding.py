"""Grounding constraint and verifier (thesis Ch.4, hybrid system).

Valid(r)  <=>  for every substantive claim c in r there is e in E_final with S(c, e) >= lambda
(lambda = 0.55, S = MiniLM cosine). Claims are the sentences of the rationale with at least
`grounding.min_claim_words` words, excluding the JSON answer line.

Fallback ("the answer most directly supported by the evidence bundle"): score each option by its
maximum similarity to any evidence snippet; return every option scoring >= lambda, or the single
best option if none does.
"""
from __future__ import annotations

import re
from typing import Any

from ..config_loader import cfg
from ..tools.embeddings import Embedder, cosine_matrix, get_embedder

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_JSONISH = re.compile(r"[{}\[\]]|correct_answers")


def split_claims(text: str, min_words: int | None = None) -> list[str]:
    min_words = int(cfg("grounding.min_claim_words", 5) if min_words is None else min_words)
    claims = []
    for s in _SENT_SPLIT.split(text or ""):
        s = s.strip(" -*\t")
        if len(s.split()) >= min_words and not _JSONISH.search(s):
            claims.append(s)
    return claims


def check_grounding(text: str, evidence: list[str], *, lam: float | None = None,
                    embedder: Embedder | None = None) -> dict[str, Any]:
    """Return {valid, claims, unsupported, min_support}. No claims -> valid (nothing to contradict);
    claims but no evidence -> invalid."""
    lam = float(cfg("grounding.lambda", 0.55) if lam is None else lam)
    claims = split_claims(text)
    if not claims:
        return {"valid": True, "claims": 0, "unsupported": [], "min_support": None}
    if not evidence:
        return {"valid": False, "claims": len(claims), "unsupported": claims, "min_support": 0.0}
    embedder = embedder or get_embedder()
    sims = cosine_matrix(embedder.encode(claims), embedder.encode(evidence))
    support = sims.max(axis=1)
    unsupported = [c for c, s in zip(claims, support) if s < lam]
    return {"valid": not unsupported, "claims": len(claims), "unsupported": unsupported,
            "min_support": float(support.min())}


def option_letter(option: str) -> str:
    m = re.match(r"\s*([A-Za-z])[.)]", option)
    return m.group(1).upper() if m else option.strip()[:1].upper()


def evidence_supported_answer(options: list[str], evidence: list[str], *, lam: float | None = None,
                              embedder: Embedder | None = None) -> tuple[list[str], dict[str, float]]:
    lam = float(cfg("grounding.lambda", 0.55) if lam is None else lam)
    if not options:
        return [], {}
    if not evidence:
        return [], {}
    embedder = embedder or get_embedder()
    texts = [re.sub(r"^\s*[A-Za-z][.)]\s*", "", o) for o in options]
    sims = cosine_matrix(embedder.encode(texts), embedder.encode(evidence)).max(axis=1)
    scores = {option_letter(o): float(s) for o, s in zip(options, sims)}
    chosen = sorted(k for k, s in scores.items() if s >= lam)
    if not chosen:
        chosen = [max(scores, key=scores.get)]
    return chosen, scores


def verify(answer: list[str], rationale: str, options: list[str], evidence: list[str], *, action: str,
           embedder: Embedder | None = None) -> tuple[list[str], dict[str, Any]]:
    """Post-hoc verifier. action: flag (record only) | fallback (replace an ungrounded answer)."""
    report = check_grounding(rationale, evidence, embedder=embedder)
    if not answer:
        report["empty_answer"] = True
    report["action"] = action
    report["fallback_used"] = False
    if action == "fallback" and (not report["valid"] or not answer):
        fb, scores = evidence_supported_answer(options, evidence, embedder=embedder)
        if fb:
            report.update(fallback_used=True, original_answer=answer, option_scores=scores)
            return fb, report
    return answer, report
