#!/usr/bin/env python3
"""Download the 12 case-study Hybrid Analysis reports (replaces the committed placeholders).

Uses the Hybrid Analysis API v2 report summary (`GET /api/v2/report/{report_id}/summary`) with the
report ids in case_study/samples/sample_manifest.json. Needs HA_API_KEY (a free Hybrid Analysis
account). Five samples have no report id in the manifest ("[UNKNOWN_ID]"); those must be supplied by
the authors or located by sha256 on hybrid-analysis.com and added to the manifest.

Each downloaded report's sha256 is written to case_study/input_data/report_hashes.json. When that
file already lists a hash (for example published by the authors), a mismatching download is
reported, so everyone can check they analyse the same report.

Hybrid Analysis terms may not allow redistributing reports; keep them out of git unless permitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.case_study import CASE_DIR, INPUT_DIR, report_path, sample_ids  # noqa: E402

API = "https://hybrid-analysis.com/api/v2/report/{rid}/summary"
HASHES = INPUT_DIR / "report_hashes.json"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    key = os.environ.get("HA_API_KEY")
    if not key:
        print("Set HA_API_KEY (Hybrid Analysis API key).")
        return 1
    with open(CASE_DIR / "samples" / "sample_manifest.json") as f:
        manifest = {s["sample_id"]: s for s in json.load(f)["samples"]}
    hashes = json.loads(HASHES.read_text()) if HASHES.exists() else {}
    status = 0
    for sid in sample_ids(args.samples):
        rid = manifest[sid].get("hybrid_analysis_id", "")
        dest = report_path(sid)
        if not rid or rid.startswith("["):
            print(f"sample {sid:02d}: no report id in the manifest (sha256 {manifest[sid]['sha256']})")
            status = 1
            continue
        if dest.exists() and not args.overwrite and "USAGE" not in dest.read_text()[:200]:
            print(f"sample {sid:02d}: already present")
            continue
        req = urllib.request.Request(API.format(rid=rid), headers={
            "api-key": key, "User-Agent": "Falcon Sandbox", "accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read()
        json.loads(body)  # must be JSON
        digest = hashlib.sha256(body).hexdigest()
        expected = hashes.get(str(sid))
        if expected and expected != digest:
            print(f"sample {sid:02d}: WARNING sha256 {digest} differs from recorded {expected}")
            status = 1
        hashes.setdefault(str(sid), digest)
        dest.write_bytes(body)
        print(f"sample {sid:02d}: saved ({len(body)} bytes, sha256 {digest})")
    HASHES.write_text(json.dumps(hashes, indent=2) + "\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
