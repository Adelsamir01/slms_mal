from __future__ import annotations

import pytest
from conftest import ScriptedLLM, requires_data

from slms_mal.benchmark import load_questions
from slms_mal.orchestration.hybrid.pipeline import run_hybrid


def _llm():
    def respond(model, prompt, purpose, n):
        if purpose == "tool_search":
            return '{"commands": [["jq", "-c", ".mitre_attcks[].technique"], ["cat", "/etc/passwd"]]}'
        return 'The report shows registry persistence. {"correct_answers": ["A"]}'
    return ScriptedLLM(respond)


def _run(ablate=()):
    q = load_questions(limit=1)[0]
    llm = _llm()
    pure = {"called": False}

    def pure_debate():
        pure["called"] = True
        return ["B"], {"turns": []}

    ans, trace = run_hybrid(q["sha256"], q["attack"], q["question"], q["options"], "MA", "MB", num_rounds=2,
                            ablate=ablate, pure_debate=pure_debate, generate_fn=llm,
                            fit=lambda m, purpose, text, build: (build(text), {}))
    return ans, trace, llm, pure


@requires_data
def test_full_hybrid(fake_embedder):
    ans, trace, llm, _ = _run()
    purposes = [c["purpose"] for c in llm.calls]
    assert purposes.count("tool_search") == 1 and purposes.count("debate") == 4
    cmds = [c for c in trace["evidence"]["tool_commands"] if "status" in c]
    assert {c["status"] for c in cmds} == {"ok", "rejected"}
    assert all("grounding" in t for t in trace["debate"]["turns"])
    assert "verifier" in trace and ans


@requires_data
@pytest.mark.parametrize("ablation", ["evidence", "debate", "grounding", "verifier", "tools"])
def test_each_ablation_removes_only_its_component(fake_embedder, ablation):
    ans, trace, llm, pure = _run((ablation,))
    purposes = [c["purpose"] for c in llm.calls]
    if ablation == "evidence":
        assert pure["called"] and ans == ["B"] and not llm.calls
        return
    assert not pure["called"]
    if ablation == "debate":
        assert "debate" not in trace and "debate" not in purposes and "reasoning" in purposes
        return
    turns = trace["debate"]["turns"]
    assert ("grounding" in turns[0]) == (ablation != "grounding")
    assert ("verifier" in trace) == (ablation != "verifier")
    assert ("tool_search" in purposes) == (ablation != "tools")


def test_unknown_ablation_rejected():
    with pytest.raises(ValueError):
        run_hybrid("x", "y", "q", [], "a", "b", ablate=("everything",))
