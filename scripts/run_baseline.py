#!/usr/bin/env python3
"""Case study, single-model baseline (thesis: Gemini 3 Pro Preview, single pass, no tools).

Sends the standard evaluation prompt plus the complete Hybrid Analysis report to one model and saves
the raw response to case_study/outputs/baseline/sample_XX_output.json.

The model is any entry in config/models.yaml (default Gemini-3-Pro-Preview through its
OpenAI-compatible endpoint; set GEMINI_API_KEY). There is no mock mode: without credentials or real
reports the script stops instead of writing outputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.case_study import CASE_DIR, StubReport, load_case_report, load_prompt, sample_ids  # noqa: E402
from slms_mal.models.inference import generate_full  # noqa: E402
from slms_mal.models.registry import get_model_spec  # noqa: E402

OUTPUT_DIR = CASE_DIR / "outputs" / "baseline"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Gemini-3-Pro-Preview")
    p.add_argument("--samples", default=None, help="comma-separated sample ids (default 1-12)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    prompt = load_prompt()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for sid in sample_ids(args.samples):
        out_path = OUTPUT_DIR / f"sample_{sid:02d}_output.json"
        if out_path.exists() and not args.overwrite:
            print(f"sample {sid:02d}: exists, skipping")
            continue
        try:
            report = load_case_report(sid)
        except (StubReport, FileNotFoundError) as e:
            print(f"sample {sid:02d}: {e}")
            failures += 1
            continue
        full_prompt = f"{prompt}\n\nDossier:\n{json.dumps(report, indent=2)}"
        res = generate_full(args.model, full_prompt, purpose="solo")
        with open(out_path, "w") as f:
            json.dump({
                "sample_id": sid, "system": "baseline", "model": args.model,
                "api_model": get_model_spec(args.model).get("api_model"),
                "raw_response": res.text, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                "latency_s": res.latency_s, "stop_reason": res.stop_reason,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }, f, indent=2)
        print(f"sample {sid:02d}: saved {out_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
