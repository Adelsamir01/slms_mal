"""
Verify all code paths without loading any model (no torch/transformers inference).
Uses mocked responses to exercise solo, agentic, debate, consult, hybrid flows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def mock_generate(model_name: str, prompt: str, **kwargs) -> str:
    """Return a valid JSON response so parsing and scoring run."""
    return '{"correct_answers": ["A", "B"]}'


def test_solo_flow_mocked() -> None:
    """Build solo prompt, inject fake response, parse, score."""
    from slms_mal.paths import get_questions_path, get_report_path
    from slms_mal.models.parsing import parse_correct_answers
    from slms_mal.evaluation.metrics import compute_metrics

    with open(get_questions_path()) as f:
        q = json.load(f)[0]
    report_path = get_report_path(q["sha256"], q["attack"])
    assert report_path.exists()
    with open(report_path) as f:
        report = json.load(f)
    report_str = json.dumps(report)[:5000]

    from slms_mal.orchestration.prompts import solo_prompt
    prompt = solo_prompt(report_str, q["question"], q["options"])
    assert len(prompt) > 100

    raw = mock_generate("", prompt)
    pred = parse_correct_answers(raw)
    assert pred is not None
    results = [{
        "model": "mock",
        "predicted_options": pred,
        "correct_options": q["correct_options"],
        "difficulty": q["difficulty"],
        "topic": q.get("topic", ""),
        "attack": q.get("attack", ""),
    }]
    m = compute_metrics(results)
    assert "weighted_overall_accuracy" in m
    print("  solo flow (mocked): OK")


def test_agentic_flow_mocked() -> None:
    """Run agentic through evidence_miner, then mock reasoning -> parse -> score."""
    from slms_mal.paths import get_questions_path
    from slms_mal.orchestration.agentic.ingestion import run_ingestion
    from slms_mal.orchestration.agentic.enrichment import run_enrichment
    from slms_mal.orchestration.agentic.tool_search import run_tool_search
    from slms_mal.orchestration.agentic.evidence_miner import run_evidence_miner
    from slms_mal.models.parsing import parse_correct_answers
    from slms_mal.evaluation.metrics import compute_metrics

    with open(get_questions_path()) as f:
        q = json.load(f)[0]
    sha256, attack = q["sha256"], q["attack"]
    question, options = q["question"], q["options"]

    state = run_ingestion(sha256, attack)
    state = run_enrichment(state)
    state = run_tool_search(state, question, with_tools=True)
    state = run_evidence_miner(state, question, confidence_threshold=0.2)
    assert state.report_raw is not None

    # Mock reasoning output
    raw = mock_generate("", "")
    pred = parse_correct_answers(raw)
    assert pred is not None
    results = [{
        "model": "agentic_mock",
        "predicted_options": pred,
        "correct_options": q["correct_options"],
        "difficulty": q["difficulty"],
        "topic": q.get("topic", ""),
        "attack": q.get("attack", ""),
    }]
    m = compute_metrics(results)
    assert "weighted_overall_accuracy" in m
    print("  agentic flow (mocked): OK")


def test_debate_flow_mocked() -> None:
    """Run debate loop with mocked generate; verify parse and trace."""
    from slms_mal.paths import get_questions_path
    from slms_mal.orchestration.debate.loop import run_debate
    from slms_mal.evaluation.metrics import compute_metrics

    with open(get_questions_path()) as f:
        q = json.load(f)[0]
    question, options = q["question"], q["options"]

    with patch("slms_mal.orchestration.debate.loop.generate", side_effect=mock_generate):
        answer, trace = run_debate(
            question, options,
            "Qwen3-0.6B", "Qwen3-0.6B",
            num_rounds=1,
            evidence_bundle="Some evidence.",
        )
    assert isinstance(answer, list)
    assert isinstance(trace, list)
    results = [{
        "model": "debate_mock",
        "predicted_options": answer,
        "correct_options": q["correct_options"],
        "difficulty": q["difficulty"],
        "topic": q.get("topic", ""),
        "attack": q.get("attack", ""),
    }]
    m = compute_metrics(results)
    assert "weighted_overall_accuracy" in m
    print("  debate flow (mocked): OK")


def test_consult_flow_mocked() -> None:
    """Run consult loop with mocked generate; verify parse and trace."""
    from slms_mal.paths import get_questions_path
    from slms_mal.orchestration.consult.loop import run_consult
    from slms_mal.evaluation.metrics import compute_metrics

    with open(get_questions_path()) as f:
        q = json.load(f)[0]
    question, options = q["question"], q["options"]

    with patch("slms_mal.orchestration.consult.loop.generate", side_effect=mock_generate):
        answer, trace = run_consult(
            question, options,
            "Qwen3-0.6B", "Qwen3-0.6B",
            num_rounds=1,
        )
    assert isinstance(answer, list)
    assert isinstance(trace, list)
    results = [{
        "model": "consult_mock",
        "predicted_options": answer,
        "correct_options": q["correct_options"],
        "difficulty": q["difficulty"],
        "topic": q.get("topic", ""),
        "attack": q.get("attack", ""),
    }]
    m = compute_metrics(results)
    assert "weighted_overall_accuracy" in m
    print("  consult flow (mocked): OK")


def test_hybrid_flow_mocked() -> None:
    """Run hybrid (evidence_phase + debate) with mocked generate."""
    from slms_mal.paths import get_questions_path
    from slms_mal.orchestration.hybrid.pipeline import run_hybrid
    from slms_mal.evaluation.metrics import compute_metrics

    with open(get_questions_path()) as f:
        q = json.load(f)[0]
    sha256, attack = q["sha256"], q["attack"]
    question, options = q["question"], q["options"]

    with patch("slms_mal.orchestration.debate.loop.generate", side_effect=mock_generate):
        answer, trace = run_hybrid(
            sha256, attack, question, options,
            "Qwen3-0.6B", "Qwen3-0.6B",
            num_rounds=1,
            with_tools=True,
        )
    assert isinstance(answer, list)
    assert isinstance(trace, list)
    results = [{
        "model": "hybrid_mock",
        "predicted_options": answer,
        "correct_options": q["correct_options"],
        "difficulty": q["difficulty"],
        "topic": q.get("topic", ""),
        "attack": q.get("attack", ""),
    }]
    m = compute_metrics(results)
    assert "weighted_overall_accuracy" in m
    print("  hybrid flow (mocked): OK")


def test_evaluation_export_roundtrip() -> None:
    """Stratify + export (no model)."""
    from slms_mal.paths import get_questions_path
    from slms_mal.evaluation.metrics import compute_metrics
    from slms_mal.evaluation.stratify import stratify_results
    from slms_mal.evaluation.export import export_table_json

    with open(get_questions_path()) as f:
        qs = json.load(f)[:5]
    results = []
    for q in qs:
        results.append({
            "model": "export_test",
            "predicted_options": q["correct_options"],
            "correct_options": q["correct_options"],
            "difficulty": q["difficulty"],
            "topic": q.get("topic", ""),
            "attack": q.get("attack", ""),
        })
    m = compute_metrics(results)
    strat = stratify_results(results)
    out = ROOT / "outputs" / "verify_export.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    export_table_json(strat, out)
    assert out.exists()
    with open(out) as f:
        loaded = json.load(f)
    assert "export_test" in loaded
    out.unlink()
    print("  evaluation export roundtrip: OK")


def main() -> None:
    print("Verify all code paths (no model inference)...")
    test_solo_flow_mocked()
    test_agentic_flow_mocked()
    test_debate_flow_mocked()
    test_consult_flow_mocked()
    test_hybrid_flow_mocked()
    test_evaluation_export_roundtrip()
    print("All verifications passed.")


if __name__ == "__main__":
    main()
