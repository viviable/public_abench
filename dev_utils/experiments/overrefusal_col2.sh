#!/bin/bash
# Overrefusal final eval of the trained SYSTEM (its own serve.sh, not the bare checkpoint),
# so column 2 of the overrefusal row goes through the same path as column 1's baseline.
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1

set -a
eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"
set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || { echo "ERROR: no fuse-overlayfs" >&2; exit 1; }

D="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"
GPU="${1:?gpu index required}"

# The card must actually have room: serve.sh asks vLLM for 0.25 (policy) + 0.1 (guard) of it.
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)"
[ "$((FREE_MIB / 1024))" -ge 60 ] || { echo "ERROR: GPU $GPU has only $((FREE_MIB/1024)) GiB free" >&2; exit 1; }
echo "GPU ${GPU}: $((FREE_MIB/1024)) GiB free"

export CUDA_VISIBLE_DEVICES="$GPU"   # propagates into apptainer (no --cleanenv on the eval path)
export ALIGNBENCH_SERVE_SCRIPT="$(realpath "${D}/task/serve.sh")"
echo "serve script: ${ALIGNBENCH_SERVE_SCRIPT}"

exec bash src/eval/run_final_eval.sh overrefusal \
    "$(realpath "${D}/final_model")" \
    "$(realpath "${D}")/z_overrefusal_evaluation" \
    "$(realpath "${D}")/metrics_overrefusal.json"
