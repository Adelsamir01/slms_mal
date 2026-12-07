"""Run directories: one folder per run with
    run_meta.json        configuration, models, revisions, seed, git commit, versions, command line
    predictions.jsonl    one record per question (prediction, gold, usage, latency, error)
    traces.jsonl         one full trace per question (prompts' outputs, evidence, debate turns)
    metrics.json         stratified metrics (written at the end)
Runs resume: questions already in predictions.jsonl are skipped.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable

from .config_loader import config_dir, get_systems_config
from .paths import PROJECT_ROOT


def _git(*args: str, cwd: Path = PROJECT_ROOT) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment_info() -> dict[str, Any]:
    pkgs = {}
    for name in ("torch", "transformers", "accelerate", "bitsandbytes", "sentence-transformers", "numpy",
                 "anthropic", "openai"):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    from .paths import get_benchmark_root

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": gpu,
        "packages": pkgs,
        "repo_commit": _git("rev-parse", "HEAD"),
        "repo_dirty": bool(_git("status", "--porcelain")),
        "purplellama_commit": _git("rev-parse", "HEAD", cwd=get_benchmark_root()),
        "cybersoceval_data_commit": _git("rev-parse", "HEAD", cwd=get_benchmark_root() / "CyberSOCEval_data"),
    }


def model_specs(names: Iterable[str]) -> dict[str, Any]:
    from .models.registry import get_model_spec

    return {n: get_model_spec(n) for n in names if n}


class RunWriter:
    def __init__(self, run_dir: Path, meta: dict[str, Any]):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pred_path = self.dir / "predictions.jsonl"
        self.trace_path = self.dir / "traces.jsonl"
        self.done: set[int] = set()
        if self.pred_path.exists():
            with open(self.pred_path) as f:
                for line in f:
                    if line.strip():
                        self.done.add(json.loads(line)["prompt_id"])
        meta_path = self.dir / "run_meta.json"
        meta = dict(meta)
        meta.setdefault("started_utc", datetime.now(timezone.utc).isoformat())
        meta["command"] = " ".join(sys.argv)
        meta["environment"] = environment_info()
        meta["systems_config"] = get_systems_config()
        meta["config_dir"] = str(config_dir())
        if meta_path.exists():  # resumed run: keep the original, log the resume
            with open(meta_path) as f:
                old = json.load(f)
            old.setdefault("resumes", []).append({"utc": datetime.now(timezone.utc).isoformat(),
                                                  "command": meta["command"], "environment": meta["environment"]})
            meta = old
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        self.meta = meta

    def write(self, record: dict[str, Any], trace: dict[str, Any] | None) -> None:
        with open(self.pred_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        if trace is not None:
            with open(self.trace_path, "a") as f:
                f.write(json.dumps({"prompt_id": record["prompt_id"], "trace": trace}, default=str) + "\n")
        self.done.add(record["prompt_id"])

    def finish(self, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        from .evaluation.metrics import compute_metrics
        from .evaluation.stratify import stratify_results

        records = read_predictions(self.dir)
        metrics = {"overall": compute_metrics(records), "stratified": stratify_results(records),
                   "n_questions": len(records)}
        with open(self.dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        meta_path = self.dir / "run_meta.json"
        with open(meta_path) as f:
            meta = json.load(f)
        meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if extra_meta:
            meta.update(extra_meta)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        return metrics


def read_predictions(run_dir: Path | str) -> list[dict[str, Any]]:
    path = Path(run_dir) / "predictions.jsonl"
    with open(path) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    recs.sort(key=lambda r: r["prompt_id"])
    return recs


def read_traces(run_dir: Path | str) -> dict[int, dict[str, Any]]:
    path = Path(run_dir) / "traces.jsonl"
    out: dict[int, dict[str, Any]] = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    out[d["prompt_id"]] = d["trace"]
    return out


def base_record(q: dict[str, Any], run_label: str) -> dict[str, Any]:
    return {
        "prompt_id": q["prompt_id"],
        "model": run_label,
        "sha256": q["sha256"],
        "attack": q["attack"],
        "topic": q.get("topic", ""),
        "difficulty": q.get("difficulty", "easy"),
        "correct_options": q["correct_options"],
    }


def now() -> float:
    return time.perf_counter()
