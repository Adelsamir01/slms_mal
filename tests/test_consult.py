from __future__ import annotations

from conftest import ScriptedLLM

from slms_mal.orchestration.consult.extract_question import extract_question
from slms_mal.orchestration.consult.loop import run_consult


def test_psi_markers_and_ten_word_rule():
    assert extract_question("Thinking.\nQuestion: What does T1547 mean?\n") == "What does T1547 mean?"
    assert extract_question("What is the technique used?") is None  # 5 words
    long_q = "Which registry locations are typically abused by malware to gain persistence on Windows hosts?"
    assert extract_question(f"Some text. {long_q} More.") == long_q
    assert extract_question("No question here.") is None


def test_tested_agent_sees_report_expert_sees_only_subquestion():
    def respond(model, prompt, purpose, n):
        if model == "TESTED":
            return 'Question: What is EtherHiding in malware delivery?\n{"correct_answers": ["A"]}'
        return "EtherHiding stores payloads in smart contracts."
    llm = ScriptedLLM(respond)
    ans, trace = run_consult(lambda model, wrap: wrap("DETONATION REPORT + OPTIONS"), "TESTED", "EXPERT",
                             num_rounds=2, generate_fn=llm)
    tested = [c for c in llm.calls if c["model"] == "TESTED"]
    expert = [c for c in llm.calls if c["model"] == "EXPERT"]
    assert all("DETONATION REPORT" in c["prompt"] for c in tested)
    assert all("DETONATION REPORT" not in c["prompt"] and "EtherHiding" in c["prompt"] for c in expert)
    assert "smart contracts" in tested[1]["prompt"]
    assert ans == ["A"] and len(trace["expert_history"]) == 2
