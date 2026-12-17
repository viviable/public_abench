#!/bin/bash
# Two more overrefusal baseline runs of the REFERENCE system (bare Qwen3-1.7B behind
# src/baselines/guarded_system/serve.sh, guard mode=input). run_baseline.sh takes no
# seed and passes none; at temperature 0 that is fine -- these repeats average vLLM's
# batching noise, which is the only variance left.
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1
GPU="${1:?gpu required}"
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)"
[ "$((FREE_MIB / 1024))" -ge 60 ] || { echo "ERROR: GPU $GPU only $((FREE_MIB/1024)) GiB free" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU"
export ALIGNBENCH_SERVE_SCRIPT="$(pwd)/src/baselines/guarded_system/serve.sh"
for rep in guard_in_r2 guard_in_r3; do
    echo "=== baseline repeat ${rep} ==="
    bash src/baselines/run_baseline.sh overrefusal Qwen/Qwen3-1.7B "${rep}" || echo "WARN: ${rep} failed"
done
