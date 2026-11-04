[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--032--42936--0__3-blue)](https://doi.org/10.1007/978-3-032-42936-0_3)

Codebase for *"Small, Free, and Effective: Orchestrating Open-Weight Small Language Models to Outperform Single LLM for Malware Analysis"*, published at RAID 2026 (Springer LNCS vol. 17160, pp. 61–91).

All code lives under `slms_mal/` and refers to **PurpleLlama** (CyberSecEval benchmark) for data paths only.

## PurpleLlama and data

1. **Clone this repo and pull PurpleLlama** (and its data submodule) in one go:

   ```bash
   git clone --recurse-submodules https://github.com/Adelsamir01/slms_mal.git
   cd slms_mal
   ```

2. **If you already cloned without submodules**, fetch PurpleLlama and its data:

   ```bash
   git submodule update --init --recursive
   cd PurpleLlama && git submodule update --init --recursive && cd ..
   ```

   PurpleLlama link: **https://github.com/meta-llama/PurpleLlama**  
   Its data submodule (CyberSOCEval): **https://github.com/CrowdStrike/CyberSOCEval_data**

3. **Benchmark symlink** (Hybrid Analysis data for malware benchmark):

   The malware benchmark expects Hybrid Analysis reports under  
   `PurpleLlama/CybersecurityBenchmarks/datasets/crwd_meta/malware_analysis/hybrid-analysis/`.  
   After PurpleLlama (and its submodule) are present, either clone the data and link by hand:

   ```bash
   cd PurpleLlama
   git submodule update --init --recursive   # if not done above
   cd CybersecurityBenchmarks/datasets/crwd_meta/malware_analysis
   ln -sf ../../../../CyberSOCEval_data/data/hybrid-analysis hybrid-analysis
   ```

   Or run (inits submodule if needed and creates the symlink):

   ```bash
   python scripts/ensure_benchmark_data.py
   ```

## Setup

1. **Python env** (use a virtualenv; do not commit `.venv` / `venv` / `env` or `.env` files)
   ```bash
   pip install -r requirements.txt
   ```

2. **Paths**  
   By default the code assumes PurpleLlama is at `PurpleLlama/` (repo root). Override with:
   ```bash
   export PURPLE_LLAMA_PATH=/path/to/PurpleLlama
   ```

## Usage

- **Solo baseline** (one model on full benchmark):
  ```bash
  python scripts/run_solo_baselines.py --model Qwen3-4B [--limit 5]
  ```
  Output: `outputs/solo_Qwen3_4B.json` and `outputs/solo_Qwen3_4B_results.json`.

- **Orchestration** (agentic / debate / consult / hybrid):
  ```bash
  python scripts/run_orchestration.py --system agentic --model-a Qwen3-4B [--limit 5]
  python scripts/run_orchestration.py --system debate --model-a Qwen3-4B --model-b Foundation-Sec-8B [--rounds 7]
  python scripts/run_orchestration.py --system consult --model-a Qwen3-4B --model-b Foundation-Sec-8B
  python scripts/run_orchestration.py --system hybrid --model-a Qwen3-4B --model-b Foundation-Sec-8B [--no-tools]
  ```
  Output: `outputs/<system>_<model_a>_<model_b>.json`.

- **Plots** (from exported JSON):
  ```bash
  python scripts/plot_figures.py [--input-dir outputs --out-dir outputs/figures]
  ```




## Layout

- `config/` — benchmark, models, systems YAML.
- `slms_mal/` — package: paths, config_loader, models (registry, inference, parsing), evaluation (metrics, stratify, export), tools (sandbox, mitre), orchestration (state, prompts, agentic, debate, consult, hybrid).
- `scripts/` — ensure_benchmark_data, run_solo_baselines, run_orchestration, plot_figures.

Models are defined in `config/models.yaml` (Hugging Face IDs). Add API keys via env if you add API-based models.

## Testing

- **1. Environment (recommended)**  
  From the repo root:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

- **2. Benchmark data**  
  Make sure PurpleLlama and CyberSOCEval_data are present (see above), then:
  ```bash
  python scripts/ensure_benchmark_data.py
  ```
  This checks that `questions.json` exists and that Hybrid Analysis reports are reachable under `hybrid-analysis/`.

- **3. Core tests (no GPU required)**  
  These exercise parsing, metrics, data paths, and mocked end‑to‑end flows:
  ```bash
  source .venv/bin/activate
  python tests/test_metrics_and_parsing.py
  python tests/test_data_and_pipeline.py
  python tests/test_models_hf_links.py
  python tests/verify_all_no_inference.py
  ```
  All of the above should complete without errors on a CPU‑only machine (internet is required for `test_models_hf_links.py` to reach the Hugging Face Hub).

- **4. Optional: quick real‑model sanity checks**  
  To verify that inference and orchestration work end‑to‑end with a real (tiny) HF model, you can run:
  ```bash
  # Solo baseline on 2 questions with a tiny model
  source .venv/bin/activate
  python scripts/run_solo_baselines.py --model Tiny-GPT2 --limit 2

  # Orchestration systems on 1 question each (CPU or GPU, depending on your setup)
  python scripts/run_orchestration.py --system agentic --model-a Tiny-GPT2 --limit 1 --no-tools
  python scripts/run_orchestration.py --system debate  --model-a Tiny-GPT2 --model-b Tiny-GPT2 --limit 1 --rounds 1
  python scripts/run_orchestration.py --system consult --model-a Tiny-GPT2 --model-b Tiny-GPT2 --limit 1 --rounds 1
  python scripts/run_orchestration.py --system hybrid  --model-a Tiny-GPT2 --model-b Tiny-GPT2 --limit 1 --rounds 1 --no-tools
  ```
  These runs require internet access to download the model from the Hugging Face Hub. Larger models listed in `config/models.yaml` may require a GPU and more memory; invocation is the same, but you should adapt resource configuration to your environment (e.g., wrap the commands in your cluster’s `srun`/`sbatch` if applicable).


## Case Study: Wild Malware Evaluation

A detailed case study evaluating the SLM ensemble against complex, novel malware techniques (EtherHiding, ClickFix) not present in the standard benchmark.

### Directory Structure (`case_study/`)

*   **`samples/sample_manifest.json`**: Metadata for the 12 selected wild samples (hashes, Report IDs).
*   **`ground_truth/ground_truth_labels.json`**: Expert-verified labels (Family, Technique, MITRE IDs) based on threat intel.
*   **`input_data/`**: Directories for each sample containing the Hybrid Analysis report JSON and the standardized prompt.
*   **`supplementary/evaluation_protocol.txt`**: Complete guide to reproducing the study (Sample Collection -> Evaluation).
*   **`evaluation/`**: Anonymized outputs and scoring templates for the blinded evaluation.

### Running the Case Study

1.  **Prepare Data**: Ensure `case_study/input_data/sample_XX/hybrid_analysis_report.json` files are populated (see `evaluation_protocol.txt`).

2.  **Run Baseline (Single SLM)**:
    ```bash
    python scripts/run_baseline.py
    ```
    Outputs to `case_study/outputs/baseline/`.

3.  **Run Hybrid System**:
    ```bash
    python scripts/run_hybrid.py
    ```
    Outputs to `case_study/outputs/hybrid/` (includes debate traces).

4.  **Blinded Evaluation**:
    *   **Anonymize**: `python scripts/anonymize_outputs.py`
    *   **Score**: Evaluators score the anonymized JSONs in `case_study/evaluation/anonymized/`.
    *   **Aggregate**: `python scripts/aggregate_results.py` to reveal accuracy.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{elzemity2026smaller,
  title     = {Small, Free, and Effective: Orchestrating Open-Weight Small Language Models to Outperform Single {LLM} for Malware Analysis},
  author    = {Adel ElZemity and Shujun Li and Budi Arief},
  editor    = {Bao, T. and Kemerlis, V. P. and Meng, W.},
  booktitle = {Research in Attacks, Intrusions, and Defenses (RAID 2026)},
  series    = {Lecture Notes in Computer Science},
  volume    = {17160},
  pages     = {61--91},
  publisher = {Springer},
  address   = {Cham},
  year      = {2027},
  doi       = {10.1007/978-3-032-42936-0_3}
}
```
