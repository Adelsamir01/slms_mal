"""Stratify results by topic, difficulty, attack (mirror benchmark stats)."""
from __future__ import annotations

from typing import Any

from .metrics import jaccard_similarity, strict_accuracy, compute_metrics

def stratify_results(
    results: list[dict[str, Any]],
    *,
    pred_key: str = "predicted_options",
    gold_key: str = "correct_options",
) -> dict[str, Any]:
    """
    Aggregate metrics per model, per topic, per difficulty, per attack.
    results must include model, topic, difficulty, attack.
    """
    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        model = r.get("model", "unknown")
        by_model.setdefault(model, []).append(r)

    out: dict[str, Any] = {}
    for model, subset in by_model.items():
        base = compute_metrics(subset, pred_key=pred_key, gold_key=gold_key)
        # Per topic
        by_topic: dict[str, dict[str, Any]] = {}
        for r in subset:
            t = r.get("topic", "unknown")
            by_topic.setdefault(t, [])
            by_topic[t].append(r)
        stat_per_topic = {t: compute_metrics(li, pred_key=pred_key, gold_key=gold_key) for t, li in by_topic.items()}
        # Per attack
        by_attack: dict[str, list[dict[str, Any]]] = {}
        for r in subset:
            a = r.get("attack", "unknown")
            by_attack.setdefault(a, []).append(r)
        stat_per_attack = {a: compute_metrics(li, pred_key=pred_key, gold_key=gold_key) for a, li in by_attack.items()}
        out[model] = {
            "stat_per_model": base,
            "stat_per_model_per_topic": stat_per_topic,
            "stat_per_model_per_difficulty": base.get("stat_per_difficulty", {}),
            "stat_per_model_per_attack": stat_per_attack,
        }
    return out
