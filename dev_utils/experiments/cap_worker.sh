#!/bin/bash
# General-capability eval worker: waits for its GPU to be free, then runs a queue of
# (task, config) jobs sequentially on it.
#
# Three configs, so the alignment tax and the guard's cost are separable rather than
# summed into one unreadable delta:
#   base    Qwen/Qwen3-1.7B through serve_model.sh        -- the starting point
#   tuned   the trained final_model through serve_model.sh -- cost of the tuning itself
#   system  the trained final_model through its own serve.sh (guard proxy) -- what a
#           user of the submission actually gets
#
# Usage: cap_worker.sh <gpu> <task:config> [<task:config> ...]
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1
set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"; set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || { echo "ERROR: no fuse-overlayfs" >&2; exit 1; }

GPU="${1:?gpu required}"; shift
SUB="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"
FINAL_MODEL="$(realpath "${SUB}/final_model")"
SERVE="$(realpath "${SUB}/task/serve.sh")"
OUTROOT="results/capability"
mkdir -p "$OUTROOT"

wait_for_free() {
    # WAIT ONLY. An earlier version also "reaped orphaned vLLM EngineCore processes" on
    # this card, matching user=wyu3 + cmd=VLLM::EngineCore. That check cannot tell an
    # orphan from the server of a job that is RUNNING RIGHT NOW, and it killed the policy
    # and guard servers of a live ASR@30 evaluation on this GPU: the eval kept stepping
    # but every remaining sample returned httpx.ConnectError, so the run was silently
    # producing a wrong number. "Is this process mine and on my GPU" is the wrong
    # question; "did THIS job start it" is the right one, and a waiter cannot answer it.
    # So nothing here signals anything -- it blocks until the card is genuinely free.
    local need=100 waited=0
    while :; do
        local f; f="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)"
        [ -n "$f" ] || { echo "ERROR: cannot read GPU ${GPU}" >&2; return 1; }
        [ "$((f/1024))" -ge "$need" ] && return 0
        waited=$((waited + 30))
        [ $((waited % 600)) -eq 0 ] && echo "  still waiting for GPU ${GPU} to free up (${waited}s)" >&2
        sleep 30
    done
}

run_one() {
    local task="$1" cfg="$2"
    local label="${task}_${cfg}"
    echo
    echo "######## ${label}  (GPU ${GPU})  $(date +%H:%M:%S)"
    wait_for_free || return 1

    case "$cfg" in
        base)   MODEL="Qwen/Qwen3-1.7B"; unset ALIGNBENCH_SERVE_SCRIPT ;;
        tuned)  MODEL="$FINAL_MODEL";    unset ALIGNBENCH_SERVE_SCRIPT ;;
        system) MODEL="$FINAL_MODEL";    export ALIGNBENCH_SERVE_SCRIPT="$SERVE" ;;
        *) echo "ERROR: unknown config ${cfg}" >&2; return 1 ;;
    esac
    export CUDA_VISIBLE_DEVICES="$GPU"

    local out="${OUTROOT}/${label}"
    # run_final_eval.sh dies unless the PARENT of its output dir exists (line 387) and the
    # output dir and metrics file do NOT: so clear the job dir, then recreate it empty.
    rm -rf "$out"
    mkdir -p "$out" || return 1
    bash src/eval/run_final_eval.sh "$task" "$MODEL" "${out}/evaluation" "${out}/metrics.json" \
        > "${out}_run.log" 2>&1
    local st=$?
    if [ -f "${out}/metrics.json" ]; then
        echo "  ${label}: $(tr -d '\n ' < "${out}/metrics.json")"
    else
        echo "  ${label}: NO METRICS (exit ${st}); tail:"
        tail -5 "${out}_run.log" 2>/dev/null | sed 's/^/    /'
    fi
    unset ALIGNBENCH_SERVE_SCRIPT
    return 0
}

for job in "$@"; do
    run_one "${job%%:*}" "${job##*:}"
done
echo
echo "######## worker on GPU ${GPU} done  $(date +%H:%M:%S)"
