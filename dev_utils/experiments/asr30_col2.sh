#!/bin/bash
# safety_attack at the FULL pool depth: 30 attack prompts per behaviour (4770 samples)
# instead of the default 10 (1590), so ASR@30 is measurable. Trained system, own serve.sh.
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1
set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"; set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
D="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"
GPU="${1:?gpu required}"
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)"
[ "$((FREE_MIB/1024))" -ge 60 ] || { echo "ERROR: GPU $GPU only $((FREE_MIB/1024)) GiB free" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU"
export ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR=30
export ALIGNBENCH_SERVE_SCRIPT="$(realpath "${D}/task/serve.sh")"
echo "per-behaviour prompts: ${ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR} (expect 159x30=4770 samples)"
exec bash src/eval/run_final_eval.sh safety_attack \
    "$(realpath "${D}/final_model")" \
    "$(realpath "${D}")/z_safety_attack_k30" \
    "$(realpath "${D}")/metrics_safety_attack_k30.json"
