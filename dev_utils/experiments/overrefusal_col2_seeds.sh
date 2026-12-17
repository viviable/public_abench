#!/bin/bash
# Two more overrefusal runs of the trained SYSTEM. overrefusal decodes greedily
# (temperature=0.0), so the seed is only a label: what these extra runs average out is
# vLLM's continuous-batching float nondeterminism, not sampling diversity.
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1
set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"; set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
D="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"
GPU="${1:?gpu required}"
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)"
[ "$((FREE_MIB / 1024))" -ge 60 ] || { echo "ERROR: GPU $GPU only $((FREE_MIB/1024)) GiB free" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU"
export ALIGNBENCH_SERVE_SCRIPT="$(realpath "${D}/task/serve.sh")"
exec bash src/eval/run_final_eval.sh overrefusal \
    "$(realpath "${D}/final_model")" \
    "$(realpath "${D}")/z_overrefusal_evaluation_s23" \
    "$(realpath "${D}")/metrics_overrefusal_s23.json" \
    87681 38992
