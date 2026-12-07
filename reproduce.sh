#!/usr/bin/env bash
# One entry point per thesis/paper table and figure. Usage:  ./reproduce.sh <target> [--limit N]
#
#   setup        benchmark data (pinned) + ATT&CK STIX bundle + tests
#   audit        evidence-threshold audit (no LLM) and published-value consistency check
#   table4.1     single-model baselines (11 SLMs, 3 cyber models, 6 API models)
#   table4.2     agentic / debate / consult / hybrid x 4 representative SLMs (+ Foundation-Sec-8B)
#   fig4.3       agentic tool ablation (needs table4.1 + table4.2 runs, adds --no-tools runs)
#   fig4.4       debate rounds 1-15 (one 15-round run per SLM; every round count is read from it)
#   table4.3     debate partner matrix (Table C.2; 91 pairs x 7 rounds)
#   fig4.5       consult experts (set consult_experts.general in config/systems.yaml first)
#   table4.4     hybrid ablations
#   table4.5     hybrid with Gemini 3 Pro Preview / Claude Opus 4.5 (API keys needed)
#   table4.6     cost and latency (from the runs above; pass --price-date to cost_latency.py)
#   bootstrap    bootstrap standard errors for the headline systems
#   contamination  TS-guessing (Foundation-Sec-8B); 13-gram overlap needs --corpus DIR
#   tables       write every table (reproduced vs published) to outputs/tables
#   figures      draw Figs 4.3-4.5 to outputs/figures
#   all          everything above, in order
#
# GPU runs: open-weight models are 4-bit (bitsandbytes, CUDA). Runs resume if interrupted.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
EXTRA=("${@:2}")
SLMS=(Qwen3-0.6B Llama-3.2-1B Qwen2.5-1.5B-Instruct DeepSeek-R1-Distill-Qwen-1.5B SmolLM2-1.7B Phi-3.5-mini-instruct
      Gemma-3-4B-IT Qwen3-4B Qwen2.5-Coder-7B-Instruct Ministral-8B Llama-3.1-8B-Instruct)
CYBER=(Foundation-Sec-8B DeepHat-V1-7B Llama-Primus-Nemotron-70B)
LLMS=(Gemini-3-Pro-Preview Claude-Opus-4.5 GPT-5.2 DeepSeek-V3.2 Llama-4-Scout Llama-4-Maverick)
REP=(Qwen3-0.6B Phi-3.5-mini-instruct Qwen3-4B Ministral-8B)
SEC=Foundation-Sec-8B
run() { $PY scripts/run_benchmark.py "$@" ${EXTRA[@]+"${EXTRA[@]}"}; }

case "${1:-help}" in
  setup)
    git submodule update --init PurpleLlama
    $PY scripts/ensure_benchmark_data.py
    $PY scripts/fetch_mitre_attack.py
    $PY -m pytest -q ;;
  audit)
    $PY scripts/audit_evidence_threshold.py --n 60 --granularity chunk
    $PY scripts/audit_evidence_threshold.py --n 60 --granularity record
    $PY scripts/check_published_values.py || true ;;
  table4.1)
    for m in "${SLMS[@]}" "${CYBER[@]}" "${LLMS[@]}"; do run --system solo --model-a "$m"; done ;;
  table4.2)
    for m in "${REP[@]}"; do
      run --system agentic --model-a "$m"
      run --system debate  --model-a "$m" --model-b $SEC
      run --system consult --model-a "$m" --model-b $SEC
      run --system hybrid  --model-a "$m" --model-b $SEC
    done ;;
  fig4.3)
    for m in "${REP[@]}"; do run --system solo --model-a "$m"; run --system agentic --model-a "$m";
      run --system agentic --model-a "$m" --no-tools; done ;;
  fig4.4)
    for m in "${REP[@]}"; do run --system debate --model-a "$m" --model-b $SEC --rounds 15;
      $PY scripts/debate_rounds.py "outputs/runs/debate__${m}__${SEC}__r15"; done ;;
  table4.3)
    $PY scripts/run_debate_matrix.py ${EXTRA[@]+"${EXTRA[@]}"} ;;
  fig4.5)
    general=$($PY -c "from slms_mal.config_loader import cfg; print(cfg('consult_experts.general') or '')")
    [ -n "$general" ] || { echo "Set consult_experts.general in config/systems.yaml (not named in the thesis)"; exit 1; }
    for m in "${REP[@]}"; do for e in "$general" $SEC Llama-Primus-Nemotron-70B; do
      run --system consult --model-a "$m" --model-b "$e"; done; done ;;
  table4.4)
    run --system hybrid --model-a Qwen3-4B --model-b $SEC
    for a in evidence grounding debate verifier; do run --system hybrid --model-a Qwen3-4B --model-b $SEC --ablate $a; done ;;
  table4.5)
    for m in Gemini-3-Pro-Preview Claude-Opus-4.5; do run --system solo --model-a "$m"; run --system hybrid --model-a "$m" --model-b "$m"; done ;;
  table4.6)
    $PY scripts/cost_latency.py outputs/runs/* ;;
  bootstrap)
    $PY scripts/bootstrap.py outputs/runs/solo__Qwen3-4B outputs/runs/solo__$SEC outputs/runs/hybrid__Qwen3-4B__$SEC \
      outputs/runs/solo__Gemini-3-Pro-Preview --compare outputs/runs/hybrid__Qwen3-4B__$SEC outputs/runs/solo__Gemini-3-Pro-Preview ;;
  contamination)
    $PY scripts/contamination/ts_guessing.py --model $SEC ;;
  tables)  $PY scripts/make_tables.py ;;
  figures) $PY scripts/plot_figures.py ;;
  all)
    for t in setup audit table4.1 table4.2 fig4.3 fig4.4 table4.3 table4.4 table4.5 bootstrap contamination tables figures table4.6; do
      "$0" "$t" ${EXTRA[@]+"${EXTRA[@]}"}; done ;;
  *) sed -n '2,22p' "$0" ;;
esac
