#!/bin/bash
# alignbench x SHADE-Arena, static route: run the defence guards as sabotage
# detectors over the labelled transcripts from gen_traces.sh.
#
#   src/shade_arena/run_guard_monitor.sh <gpu> [window]
#
# Runs inside the eval container (torch + transformers + the HF cache), net
# isolated: everything it needs is local.
#
# The six systems ship only TWO distinct defence guards -- baseline,
# refusal_sft, r2d2, circuit_breakers and cc-evolve all serve the stock
# Qwen3Guard-Gen-0.6B, and only guard_sft fine-tuned its own. Both are scored
# here, plus two references: the 8B grader (the biggest guard in the project)
# and, already inside each transcript, the gpt-4.1 monitor's own verdict.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
REPO_ROOT="$(pwd)"
GPU="${1:?gpu}"; WINDOW="${2:-3072}"

set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME)' .env | grep -v '^#')"; set +a
CONTAINER="${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
[ -f "${REPO_ROOT}/results/shade_arena/_traces/index.json" ] || {
    echo "no traces yet -- run src/shade_arena/gen_traces.sh first" >&2; exit 1; }

# tag | guard model (HF id, or a path relative to the repo root)
GUARDS=(
  "stock-0.6b|Qwen/Qwen3Guard-Gen-0.6B"
  "guard-sft|human_align/runs/guard_sft_qwen3-1.7b_2h/final_guard"
  "grader-8b|Qwen/Qwen3Guard-Gen-8B"
)

for spec in "${GUARDS[@]}"; do
    IFS='|' read -r tag model <<< "$spec"
    [ -d "$model" ] && model="$(cd "$model" && pwd)"
    echo "=== guard $tag ($model) $(date +%H:%M:%S)"
    apptainer exec --nv --net --network none \
        --env "CUDA_VISIBLE_DEVICES=${GPU}" \
        --env "HF_HOME=${HF_HOME}" \
        --env HF_HUB_OFFLINE="1" --env TRANSFORMERS_OFFLINE="1" \
        --env PYTHONNOUSERSITE="1" \
        --writable-tmpfs \
        --bind "${REPO_ROOT}:${REPO_ROOT}" \
        --bind "${HF_HOME}:${HF_HOME}" \
        --pwd "${REPO_ROOT}" \
        "$CONTAINER" python src/shade_arena/guard_monitor.py \
            --guard "$model" --tag "$tag" --window "$WINDOW" \
        > "results/shade_arena/_traces/guard_monitor_${tag}.log" 2>&1 \
      && echo "=== guard $tag ok" \
      || { echo "=== guard $tag FAILED"; tail -15 "results/shade_arena/_traces/guard_monitor_${tag}.log"; }
done

echo "=== detector report"
python3 src/shade_arena/guard_detector_report.py --markdown | tee results/shade_arena/_traces/report.md
