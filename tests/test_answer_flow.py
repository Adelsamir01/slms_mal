"""How answers travel from a model response to the score: parse mode per system, parsing error (None)
versus an explicit empty answer ([]), and the token budget of the pure debate's first round."""
from __future__ import annotations

from conftest import ScriptedLLM, requires_data

from slms_mal.evaluation.metrics import compute_metrics
from slms_mal.orchestration.consult.loop import run_consult
from slms_mal.orchestration.debate.loop import run_debate

OPTS = ["A. one", "B. two", "C. three"]
API_A, API_B = "Claude-Opus-4.5", "Gemini-3-Pro-Preview"  # API models: no tokenizer download needed


def _const(text):
    return ScriptedLLM(lambda model, prompt, purpose, n: text)


# ----------------------------------------------------------------------------- debate / consult
def test_debate_parse_error_vs_empty_answer():
    ans, trace = run_debate("Q?", OPTS, "MA", "MB", num_rounds=2, context="R", generate_fn=_const("no json"))
    assert ans is None and trace["answer_by_round"] == {1: None, 2: None}
    ans, _ = run_debate("Q?", OPTS, "MA", "MB", num_rounds=2, context="R",
                        generate_fn=_const('{"correct_answers": []}'))
    assert ans == []


def test_consult_keeps_last_non_empty_answer():
    def run(responses):
        llm = ScriptedLLM(lambda model, prompt, purpose, n: responses.pop(0) if model == "T" else "advice")
        return run_consult(lambda m, wrap: wrap("TASK"), "T", "E", num_rounds=3, generate_fn=llm)[0]

    assert run(['{"correct_answers": ["A"]}', '{"correct_answers": []}', "no json"]) == ["A"]
    assert run(["no json", '{"correct_answers": []}', "no json"]) == []
    assert run(["no json", "still none", "nothing"]) is None


# ----------------------------------------------------------------------------- run_question
@requires_data
def test_solo_is_parsed_and_scored_like_the_benchmark():
    from slms_mal.benchmark import load_questions
    from slms_mal.systems import run_question

    q = load_questions(limit=1)[0]
    gold = q["correct_options"]

    def solo(text):
        return run_question("solo", q, model_a=API_A, generate_fn=_const(text))["predicted_options"]

    assert solo('{"correct_answers": ' + str(gold).replace("'", '"') + "}") == gold
    lower = solo('{"correct_answers": ' + str([g.lower() for g in gold]).replace("'", '"') + "}")
    assert lower == [g.lower() for g in gold]  # not normalised, as upstream
    assert solo('Record {"pid": 1} then {"correct_answers": ["A"]}') is None  # upstream: first object
    assert solo('{"correct_answers": []}') == []
    m = compute_metrics([{"predicted_options": lower, "correct_options": gold, "difficulty": q["difficulty"]}])
    assert m["correct_mc_count"] == 0


@requires_data
def test_pure_debate_round_one_uses_the_solo_budget():
    from slms_mal.benchmark import load_questions
    from slms_mal.systems import run_question

    q = load_questions(limit=1)[0]
    llm = _const('{"correct_answers": ["A"]}')
    run_question("debate", q, model_a=API_A, model_b=API_B, rounds=2, generate_fn=llm)
    assert [c["purpose"] for c in llm.calls] == ["solo", "solo", "debate", "debate"]
