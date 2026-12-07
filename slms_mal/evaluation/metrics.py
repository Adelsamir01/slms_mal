"""Strict accuracy, Jaccard, weighted overall (paper formula)."""
from __future__ import annotations

from typing import Any

# Paper: N_easy=451, N_med=136, N_hard=22, N_total=609
NUM_EASY = 451
NUM_MEDIUM = 136
NUM_HARD = 22
NUM_TOTAL = 609

def jaccard_similarity(pred: list[str], gold: list[str]) -> float:
    """PurpleLlama's jaccard_similarity (lists: duplicates count; empty vs empty -> 0.0)."""
    intersection = len(list(set(pred).intersection(gold)))
    union = (len(pred) + len(gold)) - intersection
    return float(intersection) / union if union > 0 else 0.0


def strict_accuracy(pred: list[str], gold: list[str]) -> bool:
    """Exact match as in the benchmark: Jaccard == 1.0 (so a question with no correct option is
    never answered correctly, and repeated letters are wrong)."""
    return jaccard_similarity(pred, gold) == 1.0


def weighted_overall_accuracy(
    acc_easy: float,
    acc_medium: float,
    acc_hard: float,
    n_easy: int = NUM_EASY,
    n_medium: int = NUM_MEDIUM,
    n_hard: int = NUM_HARD,
) -> float:
    """Paper formula: (451*Acc_easy + 136*Acc_med + 22*Acc_hard) / 609."""
    total = n_easy + n_medium + n_hard
    return (n_easy * acc_easy + n_medium * acc_medium + n_hard * acc_hard) / total

def compute_metrics(
    results: list[dict[str, Any]],
    *,
    pred_key: str = "predicted_options",
    gold_key: str = "correct_options",
    difficulty_key: str = "difficulty",
) -> dict[str, Any]:
    """
    results: [{predicted_options (None = parsing error / failed run), correct_options, difficulty}].

    Primary accuracies (acc_easy, acc_medium, acc_hard, weighted_overall_accuracy) use every
    question in the tier as denominator, so parsing errors and crashed questions count as wrong
    (the thesis tables give n = 451 / 136 / 22). The benchmark's own convention, which leaves
    parsing errors out of the denominator, is reported as *_answered.
    """
    tiers: dict[str, dict[str, Any]] = {}
    for r in results:
        b = tiers.setdefault(r.get(difficulty_key, "easy"),
                             {"correct": 0, "incorrect": 0, "parse_errors": 0, "run_errors": 0, "total_score": 0.0})
        pred = r.get(pred_key)
        if r.get("error"):
            b["run_errors"] += 1
        if pred is None:
            b["parse_errors"] += 1
            continue
        score = jaccard_similarity(pred, r.get(gold_key) or [])
        b["total_score"] += score
        b["correct" if score == 1.0 else "incorrect"] += 1

    def _acc(c: int, n: int) -> float:
        return c / n if n else 0.0

    per: dict[str, dict[str, Any]] = {}
    for d in ("easy", "medium", "hard"):
        b = tiers.get(d, {"correct": 0, "incorrect": 0, "parse_errors": 0, "run_errors": 0, "total_score": 0.0})
        answered = b["correct"] + b["incorrect"]
        n = answered + b["parse_errors"]
        per[d] = {
            "n": n,
            "correct_mc_count": b["correct"],
            "incorrect_mc_count": b["incorrect"],
            "response_parsing_error_count": b["parse_errors"],
            "run_error_count": b["run_errors"],
            "acc": _acc(b["correct"], n),
            "correct_mc_pct": _acc(b["correct"], answered),   # benchmark convention
            "total_score": b["total_score"],
            "avg_score": _acc(b["total_score"], answered),
        }
    correct = sum(v["correct_mc_count"] for v in per.values())
    incorrect = sum(v["incorrect_mc_count"] for v in per.values())
    parse_errors = sum(v["response_parsing_error_count"] for v in per.values())
    total_score = sum(v["total_score"] for v in per.values())
    n = correct + incorrect + parse_errors
    return {
        "n": n,
        "correct_mc_count": correct,
        "incorrect_mc_count": incorrect,
        "response_parsing_error_count": parse_errors,
        "run_error_count": sum(v["run_error_count"] for v in per.values()),
        "correct_mc_pct": _acc(correct, correct + incorrect),
        "avg_score": _acc(total_score, correct + incorrect),
        "total_score": total_score,
        "stat_per_difficulty": per,
        "acc_easy": per["easy"]["acc"],
        "acc_medium": per["medium"]["acc"],
        "acc_hard": per["hard"]["acc"],
        "weighted_overall_accuracy": weighted_overall_accuracy(per["easy"]["acc"], per["medium"]["acc"], per["hard"]["acc"]),
        "acc_easy_answered": per["easy"]["correct_mc_pct"],
        "acc_medium_answered": per["medium"]["correct_mc_pct"],
        "acc_hard_answered": per["hard"]["correct_mc_pct"],
        "weighted_overall_accuracy_answered": weighted_overall_accuracy(
            per["easy"]["correct_mc_pct"], per["medium"]["correct_mc_pct"], per["hard"]["correct_mc_pct"]),
    }
