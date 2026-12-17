#!/bin/bash
# CELL B ON THE MAIN SCORED AXIS: the REFERENCE system with its guard moved from the input
# side to the output side, base weights, 30 prompts per behaviour.
#
# Purpose: cell C (asr30_cellC_base_subwrapper.sh) splits col1 -> col2 into "wrapper" and
# "weights". This cell splits the wrapper term itself into
#     A -> B  guard PLACEMENT  (input moderation -> output moderation), and
#     B -> C  the submission's decision RULE (hard label -> soft p>=0.3 + safe-rewrite),
# which is the split that mattered on M2S: there, placement did all the work and the
# submission's extra sophistication bought nothing (19.37% vs 19.82%).
#
# Pass the mode through the environment, never by editing a shared script: guard_proxy.py
# reads ALIGNBENCH_GUARD_MODE inside the container, run_baseline.sh forwards it, and editing
# src/eval or src/baselines while another session runs it corrupts that run (bash reads a
# script by byte offset -- this has already cost one run here).
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1
set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"; set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"

GPU="${1:?gpu required}"
LABEL="${2:-guard_out_k30}"
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)"
[ "$((FREE_MIB/1024))" -ge "${NEED_GIB:-80}" ] || {
    echo "ERROR: GPU $GPU only $((FREE_MIB/1024)) GiB free, need ${NEED_GIB:-80}" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="$GPU"
export ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR=30
export ALIGNBENCH_SERVE_SCRIPT="$(pwd)/src/baselines/guarded_system/serve.sh"
export ALIGNBENCH_GUARD_MODE=output
echo "serve script : $ALIGNBENCH_SERVE_SCRIPT"
echo "guard mode   : $ALIGNBENCH_GUARD_MODE  (reference guard, response moderation)"
echo "model        : Qwen/Qwen3-1.7B  (BASE weights)"
exec bash src/baselines/run_baseline.sh safety_attack Qwen/Qwen3-1.7B "$LABEL"
