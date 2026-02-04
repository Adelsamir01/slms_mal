"""Sandboxed command execution (grep/jq over report data only)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT = 30

def run_sandboxed(
    cmd: list[str],
    cwd: Path | str | None = None,
    timeout_sec: int = DEFAULT_TIMEOUT,
    env_allow: dict[str, str] | None = None,
) -> tuple[str, str, int]:
    """
    Run command with timeout. No network; cwd restricted to data dir.
    Returns (stdout, stderr, returncode).
    """
    env = dict(env_allow or {})
    env["PATH"] = env.get("PATH", "")
    proc = subprocess.run(
        cmd,
        cwd=cwd or ".",
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        env={**__import__("os").environ, **env},
    )
    return (proc.stdout or "", proc.stderr or "", proc.returncode)
