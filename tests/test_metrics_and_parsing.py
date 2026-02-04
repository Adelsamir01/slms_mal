"""Test metrics and parsing without model or benchmark data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slms_mal.models.parsing import parse_correct_answers
from slms_mal.evaluation.metrics import (
    jaccard_similarity,
    strict_accuracy,
    weighted_overall_accuracy,
    compute_metrics,
)


def test_parse_correct_answers() -> None:
    assert parse_correct_answers('{"correct_answers": ["A", "B"]}') == ["A", "B"]
    assert parse_correct_answers('before {"correct_answers": ["A"]} after') == ["A"]
    assert parse_correct_answers("no json here") is None
    assert parse_correct_answers("{}") is None


def test_jaccard_strict() -> None:
    assert jaccard_similarity(["A", "B"], ["A", "B"]) == 1.0
    assert jaccard_similarity(["A"], ["A", "B"]) < 1.0
    assert strict_accuracy(["A", "B"], ["A", "B"]) is True
    assert strict_accuracy(["A"], ["A", "B"]) is False


def test_weighted_overall() -> None:
    acc = weighted_overall_accuracy(0.2, 0.1, 0.0)
    assert 0 < acc < 1


def test_compute_metrics() -> None:
    results = [
        {"predicted_options": ["A", "B"], "correct_options": ["A", "B"], "difficulty": "easy"},
        {"predicted_options": ["A"], "correct_options": ["A", "B"], "difficulty": "easy"},
        {"predicted_options": None, "correct_options": ["A"], "difficulty": "medium"},
    ]
    m = compute_metrics(results)
    assert m["correct_mc_count"] == 1
    assert m["incorrect_mc_count"] == 1
    assert m["response_parsing_error_count"] == 1
    assert "weighted_overall_accuracy" in m


if __name__ == "__main__":
    test_parse_correct_answers()
    test_jaccard_strict()
    test_weighted_overall()
    test_compute_metrics()
    print("All tests passed.")
