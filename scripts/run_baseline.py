#!/usr/bin/env python3
"""
Baseline System Evaluation Script
Runs single-model baseline (Gemini 3 Pro Preview) on all 12 samples.

Configuration:
- Model: gemini-3-pro-preview (or equivalent frontier LLM)
- Temperature: 0.0 (deterministic)
- Max tokens: 2048
- No tool access
- No multi-round reasoning
- Single-pass inference only
"""

import json
import os
from datetime import datetime
from pathlib import Path

# Configuration
MODEL_NAME = "gemini-3-pro-preview"
TEMPERATURE = 0.0
MAX_TOKENS = 2048
NUM_SAMPLES = 12

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
INPUT_DATA_DIR = PROJECT_ROOT / "case_study" / "input_data"
OUTPUT_DIR = PROJECT_ROOT / "case_study" / "outputs" / "baseline"
PROMPT_FILE = INPUT_DATA_DIR / "evaluation_prompt.txt"


def load_prompt():
    """Load the standardized evaluation prompt."""
    with open(PROMPT_FILE, "r") as f:
        return f.read()


def load_report(sample_id: int) -> dict:
    """Load Hybrid Analysis report for a sample."""
    report_path = INPUT_DATA_DIR / f"sample_{sample_id:02d}" / "hybrid_analysis_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Report not found: {report_path}")
    
    with open(report_path, "r") as f:
        return json.load(f)


def run_baseline_model(prompt: str, report: dict) -> str:
    """
    Run the baseline LLM model.
    
    This implementation uses the OpenAI client structure which is compatible with:
    - OpenAI models (GPT-4o, etc.)
    - Google models (via Gemini adapter)
    - Local models (via vLLM/Ollama)
    - DeepSeek, etc.
    
    Set BASELINE_API_KEY and BASELINE_BASE_URL env vars to configure.
    """
    try:
        import openai
    except ImportError:
        return "ERROR: Missing 'openai' package. Install with: pip install openai"

    api_key = os.environ.get("BASELINE_API_KEY")
    base_url = os.environ.get("BASELINE_BASE_URL")
    
    # MOCK MODE: If no key provided, return deterministic mock response for testing flow
    if not api_key:
        print("  WARNING: No BASELINE_API_KEY found. Using MOCK response mode.")
        return f"[MOCK RESPONSE] Malware Family: Lumma Stealer\nPrimary Technique: ClickFix\nConfidence: 0.95"

    client = openai.OpenAI(api_key=api_key, base_url=base_url)
    
    full_prompt = f"{prompt}\n\nDossier:\n{json.dumps(report, indent=2)}"
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a senior malware analyst. Be precise and concise."},
                {"role": "user", "content": full_prompt}
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"API ERROR: {str(e)}"


def save_output(sample_id: int, response: str):
    """Save baseline output for a sample."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    output = {
        "sample_id": sample_id,
        "system": "baseline",
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "raw_response": response,
        "timestamp": datetime.now().isoformat()
    }
    
    output_path = OUTPUT_DIR / f"sample_{sample_id:02d}_output.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"  Saved: {output_path}")


def main():
    """Run baseline evaluation on all samples."""
    print("=" * 60)
    print("BASELINE SYSTEM EVALUATION")
    print(f"Model: {MODEL_NAME}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Max Tokens: {MAX_TOKENS}")
    print("=" * 60)
    
    # Load standardized prompt
    prompt = load_prompt()
    print(f"\nLoaded evaluation prompt ({len(prompt)} chars)")
    
    # Process each sample
    successful = 0
    failed = 0
    
    for sample_id in range(1, NUM_SAMPLES + 1):
        print(f"\nProcessing Sample {sample_id:02d}/{NUM_SAMPLES}...")
        
        try:
            # Load report
            report = load_report(sample_id)
            print(f"  Loaded report ({len(json.dumps(report))} chars)")
            
            # Run baseline model
            response = run_baseline_model(prompt, report)
            print(f"  Got response ({len(response)} chars)")
            
            # Save output
            save_output(sample_id, response)
            successful += 1
            
        except FileNotFoundError as e:
            print(f"  SKIPPED: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            failed += 1
    
    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print(f"Successful: {successful}/{NUM_SAMPLES}")
    print(f"Failed: {failed}/{NUM_SAMPLES}")
    print("=" * 60)


if __name__ == "__main__":
    main()
