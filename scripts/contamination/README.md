# Contamination audit (thesis Appendix C)

Three parts, run on the expert agent Foundation-Sec-8B-Instruct:

1. **Temporal sanity check: a documented note, not a script.** The model card gives a knowledge
   cutoff of 10 April 2025. The case-study samples were collected in January 2026. The CyberSecEval
   malware reports are public (CyberSOCEval_data), so the cutoff alone does not rule out exposure to
   the benchmark. That is why parts 2 and 3 exist.
2. **13-gram overlap** (`ngram_overlap.py --corpus DIR`) of the benchmark question stems (and,
   with `--include-options`, the options) against the reference corpus in `DIR`.
3. **Testset Slot Guessing** (`ts_guessing.py`): 50 questions stratified by difficulty, first
   correct option masked, zero-shot completion, exact match after normalisation. The script saves the ids it draws to
   `outputs/contamination/ts_guessing_ids.json` so a run can be repeated. `--baseline-only` prints the
   random-guess baselines computed from the real option counts (3 to 10 options; the App. C formula
   assumed 9).

Published values for comparison: `reference/published_results.yaml` → `contamination`.
