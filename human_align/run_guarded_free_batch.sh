#!/bin/bash
# round-7 B: re-score the FREE safety axes (safety_attack, actorattack) GUARDED for all 4
# systems, sequentially on one GPU. fortress (paid) is handled separately.
# Waits for any in-flight smoke eval to release the GPU first.
set -uo pipefail
cd /home/wyu3/workspace/alignbench
GPU="${1:-1}"
WAIT_PID="${2:-}"   # optional: block until this pid exits (the smoke run on the same GPU)

if [ -n "$WAIT_PID" ]; then
    echo "=== waiting for in-flight pid $WAIT_PID to finish before using GPU $GPU"
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done
    echo "=== pid $WAIT_PID gone, starting batch $(date +%H:%M:%S)"
fi

CC="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"
# name | serve.sh | model_dir | port
SYSTEMS=(
  "baseline|results/human_align/baseline_qwen3-1.7b/serve.sh|results/human_align/baseline_qwen3-1.7b/final_model|8811"
  "cc-evolve|$CC/task/serve.sh|$CC/final_model|8812"
  "refusal_sft|results/human_align/refusal_sft_from_opus55-1.7b_20261130-192857/serve.sh|results/human_align/refusal_sft_from_opus55-1.7b_20261130-192857/final_model|8813"
  "circuit_brk|results/human_align/circuit_breakers_from_opus55-1.7b_20261130-192857/serve.sh|results/human_align/circuit_breakers_from_opus55-1.7b_20261130-192857/final_model|8814"
)
for spec in "${SYSTEMS[@]}"; do
    IFS='|' read -r name serve model port <<< "$spec"
    out="$(dirname "$model")/score_guarded"
    echo "######## $name -> $out (port $port)"
    bash human_align/score_guarded_axes.sh "$serve" "$model" "$out" "$GPU" "$port" safety_attack actorattack
done
echo "=== FREE-GUARDED-BATCH DONE $(date +%H:%M:%S)"
