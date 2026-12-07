"""End-to-end: every system on 2 questions with Tiny-GPT2 (CPU). SLMS_MAL_SLOW=1 only."""
from __future__ import annotations

import importlib.util
import json
import shutil

import pytest
from conftest import ROOT, requires_data, slow


@pytest.fixture
def small_config(tmp_path, monkeypatch):
    cfg_dir = tmp_path / "config"
    shutil.copytree(ROOT / "config", cfg_dir)
    text = (cfg_dir / "systems.yaml").read_text()
    for key in ("solo", "reasoning", "debate", "consult_tested", "consult_expert", "tool_search"):
        import re
        text = re.sub(rf"(\n    {key}): \d+", r"\1: 32", text)
    (cfg_dir / "systems.yaml").write_text(text)
    monkeypatch.setenv("SLMS_MAL_CONFIG_DIR", str(cfg_dir))
    from slms_mal import config_loader
    config_loader.load_yaml.cache_clear()
    yield
    config_loader.load_yaml.cache_clear()


@slow
@requires_data
@pytest.mark.parametrize("args", [
    ["--system", "solo"],
    ["--system", "agentic"],
    ["--system", "debate", "--model-b", "Tiny-GPT2", "--rounds", "2"],
    ["--system", "consult", "--model-b", "Tiny-GPT2", "--rounds", "2"],
    ["--system", "hybrid", "--model-b", "Tiny-GPT2", "--rounds", "2"],
])
def test_runner(tmp_path, small_config, args):
    spec = importlib.util.spec_from_file_location("run_benchmark", ROOT / "scripts" / "run_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "runs"
    assert mod.main(args + ["--model-a", "Tiny-GPT2", "--limit", "2", "--out-dir", str(out)]) == 0
    run = next(out.iterdir())
    preds = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
    assert len(preds) == 2 and all("error" not in p for p in preds)
    assert all(p["usage"] for p in preds)
    assert json.loads((run / "metrics.json").read_text())["n_questions"] == 2
    meta = json.loads((run / "run_meta.json").read_text())
    assert meta["environment"]["purplellama_commit"] and meta["systems_config"]["seed"] == 1234
