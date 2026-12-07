#!/usr/bin/env python3
"""Audit the evidence miner's tau > 0.65 rule (thesis Ch.4) on the real benchmark, without any LLM.

For a sample of questions it embeds every candidate snippet and the question with MiniLM and reports
how many snippets would pass the threshold. Run this before interpreting agentic/hybrid results:
with the published setting (all-MiniLM-L6-v2, question-vs-snippet cosine, 0.65) it shows whether
E_final is ever non-empty.

  python scripts/audit_evidence_threshold.py --n 60 --granularity chunk
  python scripts/audit_evidence_threshold.py --n 60 --granularity record
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.benchmark import load_questions, load_report  # noqa: E402
from slms_mal.config_loader import cfg  # noqa: E402
from slms_mal.orchestration.agentic.enrichment import run_enrichment  # noqa: E402
from slms_mal.orchestration.agentic.evidence_miner import candidate_snippets  # noqa: E402
from slms_mal.orchestration.agentic.ingestion import extract_sections, run_ingestion  # noqa: E402
from slms_mal.tools.embeddings import cosine_matrix, get_embedder  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=60, help="questions to sample (0 = all 609)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--granularity", choices=["chunk", "record"], default="chunk",
                   help="chunk: the miner's candidates (chunks + enrichment); record: one report record per snippet")
    p.add_argument("--thresholds", default="0.3,0.4,0.5,0.55,0.6,0.65")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "audits" / "evidence_threshold.json")
    args = p.parse_args(argv)

    qs = load_questions()
    if args.n:
        random.seed(args.seed)
        qs = random.sample(qs, args.n)
    emb = get_embedder()
    thresholds = [float(x) for x in args.thresholds.split(",")]
    cache: dict[tuple[str, str], tuple[list[str], object]] = {}
    rows = []
    for q in qs:
        key = (q["sha256"], q["attack"])
        if key not in cache:
            if args.granularity == "chunk":
                st_ = run_enrichment(run_ingestion(*key))
                texts = [c["snippet"] for c in candidate_snippets(st_)]
            else:
                texts = list(dict.fromkeys(r for v in extract_sections(load_report(*key)).values() for r in v))
            cache[key] = (texts, emb.encode(texts))
        texts, e = cache[key]
        taus = cosine_matrix(e, emb.encode([q["question"]]))[:, 0]
        rows.append({"prompt_id": q["prompt_id"], "candidates": len(texts), "max_tau": float(taus.max()),
                     "passing": {str(t): int((taus > t).sum()) for t in thresholds}})
    summary = {
        "granularity": args.granularity, "n_questions": len(rows),
        "embedder": cfg("evidence.embedder"), "embedder_revision": cfg("evidence.embedder_revision"),
        "max_tau_median": st.median(r["max_tau"] for r in rows),
        "max_tau_max": max(r["max_tau"] for r in rows),
        "questions_with_any_passing": {str(t): sum(r["passing"][str(t)] > 0 for r in rows) for t in thresholds},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "questions": rows}, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
