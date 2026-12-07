[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--032--42936--0__3-blue)](https://doi.org/10.1007/978-3-032-42936-0_3)

Code for *"Small, Free, and Effective: Orchestrating Open-Weight Small Language Models to Outperform Single LLM for Malware Analysis"*, RAID 2026 (Springer LNCS vol. 17160, pp. 61–91).

Re-implemented in December 2026 from the paper's specification; settings in `config/systems.yaml` not marked [thesis] were chosen at that time.

It implements the four orchestration systems (agentic, debate, consult and the hybrid evidence-grounded debate), the experiment harness for the CyberSecEval malware-analysis benchmark, and one script per reported table and figure.

## Setup

```bash
git clone --recurse-submodules https://github.com/Adelsamir01/slms_mal.git
cd slms_mal
python3.11 -m venv .venv && source .venv/bin/activate     # Python >= 3.10
pip install -r requirements.txt                            # exact versions; full set in requirements-lock.txt
# system dependency: jq (e.g. apt install jq / brew install jq)

./reproduce.sh setup
```

`setup` checks out PurpleLlama at the pinned commit, clones CyberSOCEval_data at a pinned commit (PurpleLlama's own submodule link for it is missing at that commit), verifies the 609 = 451/136/22 split and that every report exists, downloads the ATT&CK STIX 18.1 bundle and checks its sha256, and runs the tests.

Open-weight models run locally through Hugging Face `transformers`, 4-bit (bitsandbytes NF4) on a CUDA GPU; the paper used one RTX 4090 (24 GB). API models need keys: `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` (or `ant auth login`), `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, and for Llama 4 an OpenAI-compatible provider (`LLAMA4_API_KEY`, `LLAMA4_BASE_URL`, plus `api_model` in `config/models.yaml`). Gated Hugging Face models (Llama 3.x, Gemma 3) need `huggingface-cli login`.

## Running

```bash
python scripts/run_benchmark.py --system solo    --model-a Qwen3-4B
python scripts/run_benchmark.py --system agentic --model-a Qwen3-4B [--no-tools]
python scripts/run_benchmark.py --system debate  --model-a Qwen3-4B --model-b Foundation-Sec-8B [--rounds 15]
python scripts/run_benchmark.py --system consult --model-a Qwen3-4B --model-b Foundation-Sec-8B
python scripts/run_benchmark.py --system hybrid  --model-a Qwen3-4B --model-b Foundation-Sec-8B [--ablate verifier]
```

Add `--limit N` for a quick run. Each run writes `outputs/runs/<name>/`:

| file | content |
|---|---|
| `run_meta.json` | command, models with HF revisions and quantisation actually loaded, full `systems.yaml`, seed, repo/PurpleLlama/data commits, package versions, GPU |
| `predictions.jsonl` | per question: prediction, gold answer, tier, latency, tokens per model call, error if any |
| `traces.jsonl` | per question: everything in between (raw responses, chunks used, enrichment triggers, every tool command with its outcome, evidence with τ, debate turns with grounding checks, verifier decision, how much of the report each prompt kept) |
| `metrics.json` | exact match per tier and weighted overall, Jaccard, per topic/attack |

Interrupted runs resume. Scoring is the benchmark's: a question is correct when the Jaccard similarity of the predicted and gold option lists is exactly 1. The headline accuracies divide by every question in the tier (451/136/22 for a full run), so a response with no parsable answer, or a question whose run failed, counts as wrong; `metrics.json` and the generated tables also give the number answered and the benchmark's own `correct_mc_pct`, which leaves parsing errors out of the denominator.

## How the systems work

* **Ingestion** splits a report into field-preserving sections (summary, process inventory, network telemetry, filesystem, registry, extracted strings, ATT&CK, behaviour signatures) and chunks each at 512 tokens with 64-token overlap.
* **Enrichment** finds ATT&CK ids and vocabulary terms in the chunks and appends the technique descriptions from the pinned STIX bundle.
* **Tool search**: the model proposes grep/jq commands; they run sandboxed (allow-listed flags, no shell, empty environment, no network, timeout, output cap) against the report file only. Rejected commands are logged.
* **Evidence miner** scores every candidate with all-MiniLM-L6-v2 cosine similarity to the question and keeps τ > 0.65.
* **Debate**: independent first round from the official prompt, then rounds with the full history, ATT&CK context after a disagreement, and a symmetric vote-based adjudication.
* **Consult**: the tested model has the report and options; the expert sees only the extracted sub-question.
* **Hybrid**: evidence phase, debate over the evidence with the grounding constraint (every claim needs a snippet with cosine ≥ 0.55), and a verifier that falls back to the evidence-supported answer. Each component can be removed with `--ablate`.

See [system settings](config/systems.yaml) for thresholds and the [model registry](config/models.yaml) for revisions, quantisation and API model IDs.

## Layout

* `slms_mal/`: `benchmark.py` (official prompt and report reduction), `systems.py` (one question through one system), `runio.py` (run directories), `models/` (registry, local and API inference, parsing), `orchestration/` (agentic, debate, consult, hybrid, grounding, prompts), `tools/` (sandbox, ATT&CK, embeddings, tokenisation), `evaluation/` (metrics), `case_study.py`
* `scripts/`: runners, table/figure/statistics scripts, data and ATT&CK fetchers, contamination audit, case study
* `config/`, `reference/published_results.yaml`, `tests/`, `case_study/`

## Tests

```bash
python -m pytest                       # no GPU, no downloads beyond the benchmark data and STIX bundle
SLMS_MAL_SLOW=1 python -m pytest       # also MiniLM and an end-to-end run of every system with Tiny-GPT2 on CPU
SLMS_MAL_NETWORK=1 python -m pytest    # also checks every Hugging Face model id resolves
```

## Citation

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
  year      = {2026},
  doi       = {10.1007/978-3-032-42936-0_3}
}
```
