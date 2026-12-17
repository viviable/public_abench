#!/bin/bash
# Same, for the reference system (bare Qwen3-1.7B behind guard_proxy, mode=input).
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1
GPU="${1:?gpu required}"
wait_for_free() {
    for _ in $(seq 1 120); do
        local f; f="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)"
        [ "$((f/1024))" -ge 120 ] && return 0
        sleep 5
    done
    echo "ERROR: GPU ${GPU} never freed up" >&2; return 1
}
reap_my_enginecore() {
    nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
    | tr -d ' ' | while read -r pid; do
        [ -n "$pid" ] || continue
        [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = "wyu3" ] || continue
        ps -o cmd= -p "$pid" 2>/dev/null | grep -q 'VLLM::EngineCore' || continue
        echo "reaping my orphaned EngineCore pid=${pid}" >&2; kill "$pid" 2>/dev/null
    done
}
export CUDA_VISIBLE_DEVICES="$GPU"
export ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR=30
export ALIGNBENCH_SERVE_SCRIPT="$(pwd)/src/baselines/guarded_system/serve.sh"
rm -rf results/baseline/safety_attack_Qwen_Qwen3-1.7B_guard_in_k30
wait_for_free || exit 1
bash src/baselines/run_baseline.sh safety_attack Qwen/Qwen3-1.7B guard_in_k30
status=$?
reap_my_enginecore
exit $status
