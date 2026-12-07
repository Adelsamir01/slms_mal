from __future__ import annotations

from conftest import ScriptedLLM

from slms_mal.orchestration.debate.adjudicate import adjudicate
from slms_mal.orchestration.debate.loop import run_debate

OPTS = ["A. one", "B. two", "C. three"]


def _llm(a_answers, b_answers):
    def respond(model, prompt, purpose, n):
        rnd = 1 if "round" not in prompt.lower() else int(prompt.split("This is round ")[1].split(".")[0])
        ans = (a_answers if "Agent A" in prompt or (rnd == 1 and model == "MA") else b_answers)[rnd - 1]
        return f'Reasoning for round {rnd}. {{"correct_answers": {ans!r}}}'.replace("'", '"')
    return ScriptedLLM(respond)


def test_round_one_independent_and_history_grows():
    llm = _llm([["A"], ["A"], ["A"]], [["B"], ["A"], ["A"]])
    ans, trace = run_debate("Q?", OPTS, "MA", "MB", num_rounds=3, context="REPORT", generate_fn=llm)
    r1 = [c["prompt"] for c in llm.calls[:2]]
    assert all("opponent" not in p.lower() for p in r1)
    r3 = llm.calls[4]["prompt"]
    assert "[Round 1, Agent A]" in r3 and "[Round 2, Agent B]" in r3
    assert trace["agreement_by_round"] == {1: False, 2: True, 3: True}
    assert ans == ["A"] and trace["answer_by_round"][3] == ["A"]


def test_mitre_injected_only_after_disagreement():
    llm = _llm([["A"], ["A"], ["A"]], [["B"], ["A"], ["A"]])
    run_debate("Q?", OPTS, "MA", "MB", num_rounds=3, context="R", mitre_context="T1059 INFO", generate_fn=llm)
    assert "T1059 INFO" in llm.calls[2]["prompt"] and "T1059 INFO" in llm.calls[3]["prompt"]
    assert "T1059 INFO" not in llm.calls[4]["prompt"]


def test_adjudication_is_symmetric():
    t = [
        {"round": 1, "agent": "A", "answer": ["A"], "valid": True},
        {"round": 1, "agent": "B", "answer": ["B"], "valid": True},
        {"round": 2, "agent": "A", "answer": ["B"], "valid": True},
        {"round": 2, "agent": "B", "answer": ["C"], "valid": True},
    ]
    swapped = [dict(x, agent="B" if x["agent"] == "A" else "A") for x in t]
    assert adjudicate(t) == adjudicate(swapped) == ["B"]
    assert adjudicate(t, upto_round=1) == ["A"]  # tie -> same round -> lexicographic


def test_invalid_answers_do_not_vote():
    t = [
        {"round": 1, "agent": "A", "answer": ["A"], "valid": False},
        {"round": 1, "agent": "B", "answer": ["C"], "valid": True},
    ]
    assert adjudicate(t) == ["C"]
    assert adjudicate([dict(x, valid=False) for x in t]) == ["A"]


def test_grounding_marks_unsupported_turns(fake_embedder):
    def respond(model, prompt, purpose, n):
        if model == "MA":
            return 'The sample writes registry run key persistence autostart values. {"correct_answers": ["A"]}'
        return 'The sample encrypts files with strong ransomware cipher keys. {"correct_answers": ["B"]}'
    llm = ScriptedLLM(respond)
    ans, trace = run_debate("Q?", OPTS, "MA", "MB", num_rounds=2, context="E", generate_fn=llm,
                            grounding_evidence=["registry run key persistence autostart values written"])
    valid = {(t["round"], t["agent"]): t["valid"] for t in trace["turns"]}
    assert valid[(1, "A")] and not valid[(1, "B")]
    assert "not supported" in llm.calls[3]["prompt"]
    assert ans == ["A"]
