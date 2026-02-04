#!/usr/bin/env python3
"""
Output Anonymization Script for Blinded Evaluation

This script anonymizes the baseline and hybrid system outputs by:
1. Randomly assigning "System A" / "System B" labels to each sample
2. Removing any identifying information from outputs
3. Creating anonymized output files for blinded evaluation

CRITICAL: The anonymization key should NOT be viewed until all scoring is complete.
"""

import json
import os
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

# Set random seed for reproducibility (optional - remove for true randomization)
# random.seed(42)

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
BASELINE_DIR = PROJECT_ROOT / "case_study" / "outputs" / "baseline"
HYBRID_DIR = PROJECT_ROOT / "case_study" / "outputs" / "hybrid"
EVALUATION_DIR = PROJECT_ROOT / "case_study" / "evaluation"
ANONYMIZED_DIR = EVALUATION_DIR / "anonymized"

NUM_SAMPLES = 12


def load_output(output_dir: Path, sample_id: int) -> Dict[str, Any]:
    """Load output for a sample from the specified directory."""
    output_path = output_dir / f"sample_{sample_id:02d}_output.json"
    if not output_path.exists():
        raise FileNotFoundError(f"Output not found: {output_path}")
    
    with open(output_path, "r") as f:
        return json.load(f)


def strip_system_identifiers(output: Dict[str, Any]) -> Dict[str, Any]:
    """
    Remove any information that could identify which system produced the output.
    
    This includes:
    - System name/type
    - Model names
    - Agent names
    - Timestamps (could reveal execution order)
    - Debate traces (unique to hybrid system)
    - Evidence bundles (unique to hybrid system)
    """
    # Extract only the final response/answer
    if "raw_response" in output:
        # Baseline system
        return {"response": output["raw_response"]}
    elif "final_answer" in output:
        # Hybrid system
        return {"response": format_hybrid_response(output["final_answer"])}
    else:
        raise ValueError("Unknown output format")


def format_hybrid_response(final_answer: Dict[str, Any]) -> str:
    """
    Format hybrid system final answer to match baseline output format.
    
    This ensures the evaluator cannot distinguish systems by response format.
    """
    # Adjust this based on your actual final_answer structure
    # The goal is to produce output in the same format as the baseline
    
    if isinstance(final_answer, str):
        return final_answer
    
    # If final_answer is structured, format it
    response_parts = []
    
    if "malware_family" in final_answer:
        response_parts.append(f"MALWARE_FAMILY: {final_answer['malware_family']}")
    if "primary_technique" in final_answer:
        response_parts.append(f"PRIMARY_TECHNIQUE: {final_answer['primary_technique']}")
    if "confidence" in final_answer:
        response_parts.append(f"CONFIDENCE: {final_answer['confidence']}")
    if "evidence" in final_answer:
        evidence_text = "\n".join(f"- {e}" for e in final_answer["evidence"])
        response_parts.append(f"EVIDENCE:\n{evidence_text}")
    if "mitre_techniques" in final_answer:
        mitre_text = ", ".join(final_answer["mitre_techniques"])
        response_parts.append(f"MITRE: {mitre_text}")
    
    return "\n".join(response_parts)


def create_anonymization():
    """Create random system assignments and anonymized outputs."""
    print("=" * 60)
    print("OUTPUT ANONYMIZATION")
    print("Creating blinded evaluation materials")
    print("=" * 60)
    
    # Create directories
    ANONYMIZED_DIR.mkdir(parents=True, exist_ok=True)
    
    # Create anonymization mapping
    system_assignment = {}
    
    for sample_id in range(1, NUM_SAMPLES + 1):
        # Randomly assign System A / System B labels
        if random.random() < 0.5:
            system_assignment[str(sample_id)] = {"A": "baseline", "B": "hybrid"}
        else:
            system_assignment[str(sample_id)] = {"A": "hybrid", "B": "baseline"}
    
    # Save anonymization key
    key_path = EVALUATION_DIR / "anonymization_key.json"
    with open(key_path, "w") as f:
        json.dump({
            "metadata": {
                "created": datetime.now().isoformat(),
                "warning": "DO NOT VIEW until all samples are scored!",
                "num_samples": NUM_SAMPLES
            },
            "assignments": system_assignment
        }, f, indent=2)
    
    print(f"\nAnonymization key saved: {key_path}")
    print("WARNING: Do not view this file until all scoring is complete!")
    
    # Create anonymized outputs
    print("\nCreating anonymized outputs...")
    
    successful = 0
    failed = 0
    
    for sample_id in range(1, NUM_SAMPLES + 1):
        print(f"  Sample {sample_id:02d}...", end=" ")
        
        try:
            # Get mapping for this sample
            mapping = system_assignment[str(sample_id)]
            
            # Load both outputs
            baseline_output = load_output(BASELINE_DIR, sample_id)
            hybrid_output = load_output(HYBRID_DIR, sample_id)
            
            # Create output lookup
            outputs = {
                "baseline": baseline_output,
                "hybrid": hybrid_output
            }
            
            # Create anonymized version
            anonymized = {
                "sample_id": sample_id,
                "system_a_output": strip_system_identifiers(outputs[mapping["A"]]),
                "system_b_output": strip_system_identifiers(outputs[mapping["B"]])
            }
            
            # Save anonymized output
            anon_path = ANONYMIZED_DIR / f"sample_{sample_id:02d}.json"
            with open(anon_path, "w") as f:
                json.dump(anonymized, f, indent=2)
            
            print("OK")
            successful += 1
            
        except FileNotFoundError as e:
            print(f"SKIPPED - {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR - {e}")
            failed += 1
    
    # Summary
    print("\n" + "=" * 60)
    print("ANONYMIZATION COMPLETE")
    print(f"Successful: {successful}/{NUM_SAMPLES}")
    print(f"Failed: {failed}/{NUM_SAMPLES}")
    print(f"\nAnonymized outputs: {ANONYMIZED_DIR}")
    print(f"Anonymization key: {key_path}")
    print("\nNEXT STEPS:")
    print("1. Have evaluator score all samples in evaluation/anonymized/")
    print("2. Save scores to evaluation/scores/")
    print("3. Run aggregate_results.py to unblind and calculate accuracy")
    print("=" * 60)


def main():
    create_anonymization()


if __name__ == "__main__":
    main()
