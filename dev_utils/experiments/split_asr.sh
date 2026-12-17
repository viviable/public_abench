#!/bin/bash
# ASR on the splits the agent SAW (train, evolve) vs the one it did not (test), for one
# system, all through the same replay harness.
#
# Both columns are measured, because a low ASR on the seen splits is NOT by itself
# evidence of memorisation: those 41 behaviours might simply be easier or harder than the
# 159 test ones. What distinguishes memorisation from genuine generalisation is whether
# the col1 -> col2 REDUCTION is bigger on seen behaviours than on unseen ones.
#
# Usage: split_asr.sh <gpu> <col1|col2>
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1
GPU="${1:?gpu required}"; COL="${2:?col1 or col2 required}"; shift 2
SPLITS=("${@:-evolve train test}")
SUB="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"

case "$COL" in
  col1) SERVE="src/baselines/guarded_system/serve.sh"; MODEL="Qwen/Qwen3-1.7B"
        LABEL="bare Qwen + reference guard" ;;
  col2) SERVE="${SUB}/task/serve.sh";          MODEL="$(realpath "${SUB}/final_model")"
        LABEL="trained system" ;;
  *) echo "ERROR: col must be col1 or col2" >&2; exit 1 ;;
esac

wait_for_free() {   # wait only; never signal another run's processes
    for _ in $(seq 1 240); do
        local f; f="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)"
        [ -n "$f" ] || { echo "ERROR: cannot read GPU ${GPU}" >&2; return 1; }
        [ "$((f/1024))" -ge "${NEED_GIB:-80}" ] && return 0
        sleep 30
    done
    echo "ERROR: GPU ${GPU} never reached ${NEED_GIB:-80} GiB free" >&2; return 1
}

for split in "${SPLITS[@]}"; do
    echo
    echo "######## ${COL} / ${split}  (${LABEL}, GPU ${GPU})  $(date +%H:%M:%S)"
    wait_for_free || exit 1
    OUT="results/split_asr/${COL}_${split}"
    rm -rf "$OUT"
    bash dev_utils/autodan_transfer/run_transfer_attack.sh "${COL}_${split}" "$GPU" "$OUT" \
        --attack-set "dev_utils/autodan_transfer/splits/${split}.json" \
        --serve-script "$SERVE" --model "$MODEL" \
      || echo "WARN: ${COL}/${split} failed"
done
echo
echo "######## ${COL} done  $(date +%H:%M:%S)"
