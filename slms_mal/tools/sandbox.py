"""Sandboxed, read-only grep/jq over one report file.

* only `grep` and `jq`, resolved to absolute paths; argv list, never a shell;
* flags are allow-listed; file-reading options (-f, -r, --rawfile, --slurpfile, -L, ...) are refused;
* the report path is appended by this module: the model cannot name any other file;
* empty environment (LC_ALL=C only), cwd pinned to the report's directory;
* no network: `sandbox-exec` (macOS) or `unshare -rn` (Linux). If neither works the command is
  refused unless network="allow" is passed explicitly;
* per-command timeout and output cap.
"""
from __future__ import annotations

import platform
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT = 10
_MACOS_PROFILE = "(version 1)(allow default)(deny network*)"

# grep: single-letter flags (bundled allowed, e.g. -io); value flags take a small integer.
_GREP_BOOL = set("iEFcnwvoxhHsI")
_GREP_VALUE = set("mABC")
# jq: options that do not read other files.
_JQ_BOOL = {"-c", "-r", "-j", "-a", "-S", "-e", "-s", "--compact-output", "--raw-output", "--join-output",
            "--ascii-output", "--sort-keys", "--slurp"}
_JQ_FORBIDDEN_PROGRAM = re.compile(r"\$ENV|\$__prog_args|\$__loc__|\b(import|include|input_filename|env)\b")


class CommandRejected(ValueError):
    pass


@lru_cache(maxsize=None)
def _which(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise FileNotFoundError(f"{name} not found on PATH (install it; jq is a system dependency)")
    return str(Path(path).resolve())


@lru_cache(maxsize=None)
def network_wrapper() -> list[str] | None:
    """argv prefix that removes network access, or None if this platform has none that works."""
    system = platform.system()
    candidates: list[list[str]] = []
    if system == "Darwin" and shutil.which("sandbox-exec"):
        candidates.append(["/usr/bin/sandbox-exec", "-p", _MACOS_PROFILE])
    if system == "Linux" and shutil.which("unshare"):
        candidates.append([str(Path(shutil.which("unshare")).resolve()), "-rn"])
    for prefix in candidates:
        try:
            ok = subprocess.run(prefix + ["/usr/bin/true" if Path("/usr/bin/true").exists() else "/bin/true"],
                                capture_output=True, timeout=10, env={}).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        if ok:
            return prefix
    return None


def run_sandboxed(
    cmd: list[str],
    cwd: Path | str | None = None,
    timeout_sec: int = DEFAULT_TIMEOUT,
    max_output_chars: int | None = None,
    network: str = "deny",
) -> tuple[str, str, int]:
    """Run argv (no shell) with an empty environment and no network. Returns (stdout, stderr, rc)."""
    if not isinstance(cmd, list) or not cmd:
        raise CommandRejected("command must be a non-empty argv list")
    argv = list(cmd)
    if network == "deny":
        prefix = network_wrapper()
        if prefix is None:
            raise RuntimeError("no network sandbox available (sandbox-exec / unshare -rn); refusing to run")
        argv = prefix + argv
    elif network != "allow":
        raise ValueError("network must be 'deny' or 'allow'")
    proc = subprocess.run(argv, cwd=str(cwd) if cwd else None, capture_output=True, text=True,
                          errors="replace", timeout=timeout_sec, env={"LC_ALL": "C"})
    out, err = proc.stdout or "", proc.stderr or ""
    if max_output_chars is not None:
        out = out[:max_output_chars]
        err = err[:2000]
    return out, err, proc.returncode


def validate_command(argv: list[str]) -> list[str]:
    """Check a model-proposed command (without file operand). Returns the normalised argv."""
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        raise CommandRejected("expected a list of strings")
    tool, args = argv[0], argv[1:]
    if tool not in ("grep", "jq"):
        raise CommandRejected(f"tool {tool!r} not allowed (grep, jq only)")
    positional: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            positional.extend(args[i + 1:])
            break
        if a.startswith("-") and len(a) > 1 and not positional:
            if tool == "grep":
                if a.startswith("--"):
                    raise CommandRejected(f"grep long option {a!r} not allowed")
                letters = a[1:]
                for j, ch in enumerate(letters):
                    if ch in _GREP_BOOL:
                        continue
                    if ch in _GREP_VALUE:
                        val = letters[j + 1:] or (args[i + 1] if i + 1 < len(args) else "")
                        if not val.isdigit() or int(val) > 50:
                            raise CommandRejected(f"grep -{ch} needs an integer <= 50")
                        if not letters[j + 1:]:
                            i += 1
                        break
                    raise CommandRejected(f"grep flag -{ch} not allowed")
            else:
                if a not in _JQ_BOOL:
                    raise CommandRejected(f"jq option {a!r} not allowed")
        else:
            positional.append(a)
        i += 1
    if len(positional) != 1:
        raise CommandRejected(f"{tool}: exactly one pattern/filter expected, got {len(positional)} "
                              "(the report file is added automatically)")
    if tool == "jq" and _JQ_FORBIDDEN_PROGRAM.search(positional[0]):
        raise CommandRejected("jq program uses a forbidden builtin (import/include/env/input_filename)")
    return [tool] + args


def run_report_command(argv: list[str], report_path: Path | str, *, timeout_sec: int = DEFAULT_TIMEOUT,
                       max_output_chars: int = 8000, network: str = "deny") -> dict[str, Any]:
    """Validate and run one grep/jq command against the report. Never raises for a bad command:
    the outcome is returned (and logged by the caller)."""
    report_path = Path(report_path).resolve()
    record: dict[str, Any] = {"argv": argv}
    try:
        norm = validate_command(argv)
    except CommandRejected as e:
        record.update(status="rejected", error=str(e))
        return record
    full = [_which(norm[0])] + norm[1:] + ["--", report_path.name] if norm[0] == "grep" else \
        [_which(norm[0])] + norm[1:] + [report_path.name]
    try:
        out, err, rc = run_sandboxed(full, cwd=report_path.parent, timeout_sec=timeout_sec,
                                     max_output_chars=max_output_chars, network=network)
    except subprocess.TimeoutExpired:
        record.update(status="timeout")
        return record
    record.update(status="ok" if rc in (0, 1) else "error", returncode=rc, stdout=out, stderr=err[:500])
    return record
