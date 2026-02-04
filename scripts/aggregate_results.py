#!/usr/bin/env python3
"""
Results Aggregation Script

This script:
1. Loads the anonymization key
2. Loads all evaluator scores
3. Unblinds the results
4. Calculates accuracy for baseline and hybrid systems
5. Generates the final results summary

Run this ONLY after all 12 samples have been scored.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
EVALUATION_DIR = PROJECT_ROOT / "case_study" / "evaluation"
SCORES_DIR = EVALUATION_DIR / "scores"
RESULTS_DIR = PROJECT_ROOT / "case_study" / "results"
GROUND_TRUTH_FILE = PROJECT_ROOT / "case_study" / "ground_truth" / "ground_truth_labels.json"

NUM_SAMPLES = 12


def load_anonymization_key() -> Dict[str, Any]:
    """Load the anonymization key."""
    key_path = EVALUATION_DIR / "anonymization_key.json"
    if not key_path.exists():
        raise FileNotFoundError(f"Anonymization key not found: {key_path}")
    
    with open(key_path, "r") as f:
        data = json.load(f)
    
    return data["assignments"]


def load_scores() -> Dict[int, Dict[str, Any]]:
    """Load all evaluator scores."""
    scores = {}
    
    for sample_id in range(1, NUM_SAMPLES + 1):
        score_path = SCORES_DIR / f"sample_{sample_id:02d}_scores.json"
        if not score_path.exists():
            print(f"WARNING: Score file not found: {score_path}")
            continue
        
        with open(score_path, "r") as f:
            scores[sample_id] = json.load(f)
    
    return scores


def load_ground_truth() -> Dict[int, Dict[str, Any]]:
    """Load ground truth labels."""
    with open(GROUND_TRUTH_FILE, "r") as f:
        data = json.load(f)
    
    ground_truth = {}
    for sample in data["ground_truth"]:
        ground_truth[sample["sample_id"]] = sample["ground_truth"]
    
    return ground_truth


def unblind_results(
    key: Dict[str, Dict[str, str]],
    scores: Dict[int, Dict[str, Any]]
) -> Dict[str, List[Dict[str, Any]]]:
    """Unblind the evaluation results."""
    results = {
        "baseline": [],
        "hybrid": []
    }
    
    for sample_id in range(1, NUM_SAMPLES + 1):
        if sample_id not in scores:
            print(f"WARNING: No score for sample {sample_id}")
            continue
        
        sample_scores = scores[sample_id]
        mapping = key[str(sample_id)]
        
        for system_label in ["A", "B"]:
            real_system = mapping[system_label]
            score_key = f"system_{system_label.lower()}"
            
            if score_key not in sample_scores:
                print(f"WARNING: Missing {score_key} in sample {sample_id} scores")
                continue
            
            correct = sample_scores[score_key].get("correct", False)
            
            results[real_system].append({
                "sample_id": sample_id,
                "correct": correct,
                "predicted_family": sample_scores[score_key].get("predicted_family", "Unknown"),
                "predicted_technique": sample_scores[score_key].get("predicted_technique", "Unknown"),
                "rationale": sample_scores[score_key].get("rationale", "")
            })
    
    return results


def calculate_accuracy(results: List[Dict[str, Any]]) -> tuple:
    """Calculate accuracy from results list."""
    if not results:
        return 0, 0, 0.0
    
    correct = sum(1 for r in results if r["correct"])
    total = len(results)
    accuracy = correct / total * 100
    
    return correct, total, accuracy


def generate_summary(
    results: Dict[str, List[Dict[str, Any]]],
    ground_truth: Dict[int, Dict[str, Any]]
) -> Dict[str, Any]:
    """Generate the final results summary."""
    baseline_correct, baseline_total, baseline_accuracy = calculate_accuracy(results["baseline"])
    hybrid_correct, hybrid_total, hybrid_accuracy = calculate_accuracy(results["hybrid"])
    
    # Create per-sample breakdown
    per_sample_results = []
    for sample_id in range(1, NUM_SAMPLES + 1):
        baseline_result = next((r for r in results["baseline"] if r["sample_id"] == sample_id), None)
        hybrid_result = next((r for r in results["hybrid"] if r["sample_id"] == sample_id), None)
        
        gt = ground_truth.get(sample_id, {})
        
        per_sample_results.append({
            "sample_id": sample_id,
            "ground_truth": {
                "malware_family": gt.get("malware_family", "Unknown"),
                "primary_technique": gt.get("primary_technique", "Unknown")
            },
            "baseline_correct": baseline_result["correct"] if baseline_result else None,
            "baseline_prediction": {
                "family": baseline_result["predicted_family"] if baseline_result else None,
                "technique": baseline_result["predicted_technique"] if baseline_result else None
            },
            "hybrid_correct": hybrid_result["correct"] if hybrid_result else None,
            "hybrid_prediction": {
                "family": hybrid_result["predicted_family"] if hybrid_result else None,
                "technique": hybrid_result["predicted_technique"] if hybrid_result else None
            }
        })
    
    summary = {
        "evaluation_metadata": {
            "evaluator": "author with 3+ years malware analysis experience",
            "evaluation_date": datetime.now().strftime("%Y-%m-%d"),
            "blinding_protocol": "system outputs anonymized as System A/B",
            "correctness_criteria": "exact match on family AND primary technique"
        },
        "results": {
            "baseline": {
                "system": "Gemini 3 Pro Preview",
                "correct": baseline_correct,
                "total": baseline_total,
                "accuracy": round(baseline_accuracy, 1)
            },
            "hybrid": {
                "system": "Qwen3-4B + Foundation-Sec-8B",
                "correct": hybrid_correct,
                "total": hybrid_total,
                "accuracy": round(hybrid_accuracy, 1)
            }
        },
        "improvement": {
            "absolute": round(hybrid_accuracy - baseline_accuracy, 1),
            "relative": round((hybrid_accuracy - baseline_accuracy) / baseline_accuracy * 100, 1) if baseline_accuracy > 0 else 0
        },
        "per_sample_results": per_sample_results
    }
    
    return summary


def main():
    """Main function to aggregate and unblind results."""
    print("=" * 60)
    print("RESULTS AGGREGATION AND UNBLINDING")
    print("=" * 60)
    
    # Load data
    print("\nLoading anonymization key...")
    key = load_anonymization_key()
    print(f"  Loaded assignments for {len(key)} samples")
    
    print("\nLoading evaluator scores...")
    scores = load_scores()
    print(f"  Loaded scores for {len(scores)} samples")
    
    print("\nLoading ground truth...")
    ground_truth = load_ground_truth()
    print(f"  Loaded ground truth for {len(ground_truth)} samples")
    
    # Check completeness
    if len(scores) < NUM_SAMPLES:
        print(f"\nWARNING: Only {len(scores)}/{NUM_SAMPLES} samples scored!")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            print("Aborting.")
            return
    
    # Unblind results
    print("\nUnblinding results...")
    results = unblind_results(key, scores)
    
    # Calculate accuracies
    baseline_correct, baseline_total, baseline_accuracy = calculate_accuracy(results["baseline"])
    hybrid_correct, hybrid_total, hybrid_accuracy = calculate_accuracy(results["hybrid"])
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"\nBaseline: {baseline_correct}/{baseline_total} ({baseline_accuracy:.1f}%)")
    print(f"Hybrid:   {hybrid_correct}/{hybrid_total} ({hybrid_accuracy:.1f}%)")
    print(f"\nImprovement: +{hybrid_accuracy - baseline_accuracy:.1f}%")
    
    # Generate and save summary
    print("\nGenerating results summary...")
    summary = generate_summary(results, ground_truth)
    
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / "results_summary.json"
    
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"  Saved: {results_path}")
    
    # Also save detailed unblinded results
    detailed_path = RESULTS_DIR / "detailed_results.json"
    with open(detailed_path, "w") as f:
        json.dump({
            "unblinding_timestamp": datetime.now().isoformat(),
            "baseline_results": results["baseline"],
            "hybrid_results": results["hybrid"]
        }, f, indent=2)
    
    print(f"  Saved: {detailed_path}")
    
    print("\n" + "=" * 60)
    print("AGGREGATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
