#!/usr/bin/env python3
"""Download the pinned MITRE ATT&CK Enterprise STIX bundle and check its sha256.

The version is enrichment.stix_version in config/systems.yaml; url and checksum are in
slms_mal/resources/mitre_stix.json. Saved to data/mitre/enterprise-attack-<version>.json.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.config_loader import cfg  # noqa: E402
from slms_mal.tools.mitre import sha256_file, stix_manifest, stix_path  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default=str(cfg("enrichment.stix_version", "18.1")))
    args = p.parse_args(argv)
    entry = stix_manifest().get(args.version)
    if not entry:
        print(f"Version {args.version} is not pinned in slms_mal/resources/mitre_stix.json")
        return 1
    dest = stix_path(args.version)
    if dest.exists() and sha256_file(dest) == entry["sha256"]:
        print(f"OK (already present): {dest}")
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"Downloading {entry['url']}")
    urllib.request.urlretrieve(entry["url"], tmp)
    digest = sha256_file(tmp)
    if digest != entry["sha256"]:
        tmp.unlink()
        print(f"ERROR: sha256 {digest} != pinned {entry['sha256']}")
        return 1
    tmp.rename(dest)
    print(f"OK: {dest} (sha256 {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
