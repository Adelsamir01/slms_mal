# Case Study: Wild Sample Evaluation
## Hybrid SLM Malware Analysis System

This directory contains all materials for replicating the 12-sample wild malware evaluation described in Section 4.3 of the paper.

## Directory Structure

```
case_study/
├── instructions.txt              # Complete replication guide
├── README.md                     # This file
│
├── samples/
│   └── sample_manifest.json      # SHA256 hashes, HA report IDs
│
├── ground_truth/
│   └── ground_truth_labels.json  # Ground truth for all 12 samples
│
├── input_data/
│   ├── evaluation_prompt.txt     # Standardized prompt for both systems
│   └── sample_XX/                # Per-sample directories (create as needed)
│       └── hybrid_analysis_report.json
│
├── outputs/
│   ├── baseline/                 # Baseline system outputs
│   └── hybrid/                   # Hybrid system outputs with traces
│
├── evaluation/
│   ├── evaluator_instructions.txt
│   ├── anonymization_key.json    # DO NOT VIEW until scoring complete
│   ├── anonymized/               # Anonymized outputs for blinded eval
│   └── scores/                   # Evaluator scoring files
│
└── results/
    ├── results_summary.json      # Final aggregated results
    └── detailed_results.json     # Detailed per-sample breakdown
```

## Workflow Overview

### Phase 1: Sample Collection
1. Collect 12 malware samples meeting criteria in instructions.txt
2. Document in `samples/sample_manifest.json`

### Phase 2: Ground Truth Establishment
1. Locate threat intel reports from vendor sources
2. Document in `ground_truth/ground_truth_labels.json`

### Phase 3: System Evaluation
1. Prepare input data for each sample
2. Run `scripts/run_baseline.py`
3. Run `scripts/run_hybrid.py`

### Phase 4: Blinded Evaluation
1. Run `scripts/anonymize_outputs.py`
2. Have evaluator score samples following `evaluator_instructions.txt`
3. Save scores to `evaluation/scores/`

### Phase 5: Unblinding and Results
1. Run `scripts/aggregate_results.py`
2. Review results in `results/results_summary.json`

## Scripts

| Script | Purpose |
|--------|---------|
| `run_baseline.py` | Run single-model baseline on all samples |
| `run_hybrid.py` | Run hybrid two-phase system on all samples |
| `anonymize_outputs.py` | Create blinded evaluation materials |
| `aggregate_results.py` | Unblind and calculate final results |

## Expected Results

Based on the paper evaluation:
- **Baseline**: ~41.7% accuracy (5/12 samples correct)
- **Hybrid**: ~75.0% accuracy (9/12 samples correct)
- **Improvement**: +33.3% absolute improvement

## Ethical Considerations

- No actual malware binaries are included (SHA256 hashes only)
- All samples sourced from public threat intelligence feeds
- Evaluation conducted on isolated systems
- See paper for full ethical considerations
