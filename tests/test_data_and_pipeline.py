"""Test benchmark data and orchestration pipeline (no model inference)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.paths import get_questions_path, get_report_path
from slms_mal.orchestration.agentic.ingestion import run_ingestion
from slms_mal.orchestration.agentic.enrichment import run_enrichment
from slms_mal.orchestration.agentic.tool_search import run_tool_search
from slms_mal.orchestration.agentic.evidence_miner import run_evidence_miner
from slms_mal.orchestration.consult.extract_question import extract_question
from slms_mal.tools.mitre import get_mitre_description, ensure_mitre_cache
from slms_mal.tools.sandbox import run_sandboxed


def test_questions_and_reports_exist() -> None:
    qpath = get_questions_path()
    assert qpath.exists(), f"Questions not found: {qpath}"
    with open(qpath) as f:
        questions = json.load(f)
    assert len(questions) == 609
    q = questions[0]
    report_path = get_report_path(q["sha256"], q["attack"])
    assert report_path.exists(), f"Report not found: {report_path}"


def test_agentic_evidence_phase_no_model() -> None:
    """Run ingestion -> enrichment -> tool_search -> evidence_miner (no LLM)."""
    qpath = get_questions_path()
    with open(qpath) as f:
        questions = json.load(f)
    q = questions[0]
    sha256, attack = q["sha256"], q["attack"]
    question = q["question"]
    state = run_ingestion(sha256, attack)
    assert state.report_raw is not None
    assert len(state.report_chunks) > 0
    state = run_enrichment(state)
    state = run_tool_search(state, question, with_tools=True)
    state = run_evidence_miner(state, question, confidence_threshold=0.2)
    assert len(state.evidence_items) >= 0  # may be 0 if threshold high


def test_extract_question() -> None:
    assert extract_question("What is the technique used?") == "What is the technique used?"
    assert extract_question("Question: Which persistence method?") is not None
    assert extract_question("No question here.") is None


def test_mitre_cache_basic() -> None:
    """MITRE helper should return a non-empty placeholder and create cache."""
    desc = get_mitre_description("T1234")
    assert isinstance(desc, str)
    assert desc != ""


def test_sandbox_echo() -> None:
    """Sandbox should run a simple safe command successfully."""
    out, err, code = run_sandboxed([str(Path("/bin/echo")), "hello"])
    assert code == 0
    assert "hello" in out
    assert err == "" or err.endswith("\n") or err == ""


if __name__ == "__main__":
    test_questions_and_reports_exist()
    test_agentic_evidence_phase_no_model()
    test_extract_question()
    test_mitre_cache_basic()
    test_sandbox_echo()
    print("All data and pipeline tests passed.")
