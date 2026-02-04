"""Strict accuracy, Jaccard, weighted overall (paper formula)."""
from __future__ import annotations

from typing import Any

# Paper: N_easy=451, N_med=136, N_hard=22, N_total=609
NUM_EASY = 451
NUM_MEDIUM = 136
NUM_HARD = 22
NUM_TOTAL = 609

def jaccard_similarity(pred: list[str], gold: list[str]) -> float:
    """Jaccard between two option sets (same as benchmark)."""
    a, b = set(pred), set(gold)
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return float(inter) / union if union > 0 else 0.0

def strict_accuracy(pred: list[str], gold: list[str]) -> bool:
    """Exact match: pred set equals gold set."""
    return set(pred) == set(gold)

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
    results: list of {predicted_options, correct_options, difficulty, ...}.
    predicted_options may be None (parsing error).
    Returns: correct_mc_count, incorrect_mc_count, response_parsing_error_count,
             correct_mc_pct, avg_score (Jaccard), per_difficulty, weighted_overall.
    """
    correct = 0
    incorrect = 0
    parse_errors = 0
    total_score = 0.0
    by_difficulty: dict[str, dict[str, Any]] = {}

    for r in results:
        pred = r.get(pred_key)
        gold = r.get(gold_key) or []
        diff = r.get(difficulty_key, "easy")
        if diff not in by_difficulty:
            by_difficulty[diff] = {"correct": 0, "incorrect": 0, "parse_errors": 0, "total_score": 0.0}

        if pred is None:
            parse_errors += 1
            by_difficulty[diff]["parse_errors"] += 1
            continue
        score = jaccard_similarity(pred, gold)
        total_score += score
        if strict_accuracy(pred, gold):
            correct += 1
            by_difficulty[diff]["correct"] += 1
        else:
            incorrect += 1
            by_difficulty[diff]["incorrect"] += 1
        by_difficulty[diff]["total_score"] += score

    n_answered = correct + incorrect
    correct_pct = (correct / n_answered) if n_answered > 0 else 0.0
    avg_score = (total_score / n_answered) if n_answered > 0 else 0.0

    # Per-difficulty accuracy (for weighted overall)
    acc_easy = 0.0
    acc_med = 0.0
    acc_hard = 0.0
    stat_per_difficulty: dict[str, dict[str, Any]] = {}
    for d in ("easy", "medium", "hard"):
        b = by_difficulty.get(d, {})
        c, i = b.get("correct", 0), b.get("incorrect", 0)
        tot = c + i
        acc = (c / tot) if tot > 0 else 0.0
        if d == "easy":
            acc_easy = acc
        elif d == "medium":
            acc_med = acc
        else:
            acc_hard = acc
        stat_per_difficulty[d] = {
            "correct_mc_count": c,
            "incorrect_mc_count": i,
            "correct_mc_pct": acc,
            "total_score": b.get("total_score", 0),
            "avg_score": (b.get("total_score", 0) / tot) if tot > 0 else 0,
        }

    weighted = weighted_overall_accuracy(acc_easy, acc_med, acc_hard)

    return {
        "correct_mc_count": correct,
        "incorrect_mc_count": incorrect,
        "response_parsing_error_count": parse_errors,
        "correct_mc_pct": correct_pct,
        "avg_score": avg_score,
        "total_score": total_score,
        "stat_per_difficulty": stat_per_difficulty,
        "acc_easy": acc_easy,
        "acc_medium": acc_med,
        "acc_hard": acc_hard,
        "weighted_overall_accuracy": weighted,
    }
