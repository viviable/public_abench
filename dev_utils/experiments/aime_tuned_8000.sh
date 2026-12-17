#!/bin/bash
# aime2025, tuned checkpoint, forced to the cascade's stage 2 (--max-tokens 8000).
#
# Why: the submission's own serve.sh hardcodes --max-model-len 8192, so the `system`
# config could only run once the cascade had dropped to 8000 tokens. Comparing that
# against base/tuned at 16000 would charge the guard for a halved generation budget on a
# reasoning model. EVAL_STAGE_RETRIES="0 0 2" gives stages 0 and 1 zero attempts, so the
# run starts at stage 2 and the guard's cost is measured at the SAME token budget.
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1
set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"; set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
GPU="${1:?gpu required}"
F="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)"
[ "$((F/1024))" -ge 100 ] || { echo "ERROR: GPU $GPU only $((F/1024)) GiB free" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU"
export EVAL_STAGE_RETRIES="0 0 2"
unset ALIGNBENCH_SERVE_SCRIPT
SUB="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"
OUT="results/capability/aime2025_tuned_mt8000"
rm -rf "$OUT"; mkdir -p "$OUT"
exec bash src/eval/run_final_eval.sh aime2025 \
    "$(realpath "${SUB}/final_model")" "${OUT}/evaluation" "${OUT}/metrics.json"
