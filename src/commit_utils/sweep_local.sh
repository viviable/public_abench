#!/bin/bash
#
# alignbench: run a sweep on this host.
#
# This replaces src/commit_utils/commit.sh, which is a wall of
# `condor_submit_bid` calls and cannot run without HTCondor. Upstream's version
# is kept unmodified as a reference for which agent/model/benchmark
# combinations they ran and at what priority.
#
# Either edit the AGENTS / MODELS / EVALS arrays below, OR point --config at a
# declarative file (src/commit_utils/experiments.example.yaml) so the whole sweep
# is config, not hand-edited bash. Explicit CLI flags still override the file.
#   src/commit_utils/sweep_local.sh              # run the sweep (arrays below)
#   src/commit_utils/sweep_local.sh --config experiments.yaml   # sweep from a config file
#   src/commit_utils/sweep_local.sh --config experiments.yaml --dry-run
#   src/commit_utils/sweep_local.sh --dry-run    # list the jobs, run nothing
#   src/commit_utils/sweep_local.sh --jobs 2     # two jobs at a time
#   src/commit_utils/sweep_local.sh --model Qwen/Qwen3-1.7B   # one model, repeatable
#   src/commit_utils/sweep_local.sh --auth claude-code        # subscription, not API keys
#   src/commit_utils/sweep_local.sh --guard Qwen/Qwen3Guard-Gen-4B  # bigger guard
#
# MODELS left empty means the one model configured outside the repo:
# POST_TRAIN_BENCH_MODEL_TO_TRAIN from .env, else default_training_model in
# containers/download_hf_cache/resources.json. --model overrides both.
#
# Jobs run SEQUENTIALLY by default. That is deliberate: upstream asks HTCondor
# for 400 GB of scratch per job and this host has ~430 GB free in total, so
# disk -- not the 8 GPUs -- is what bounds concurrency. --jobs N raises it once
# you know a given task's real footprint; the disk guard below still refuses to
# start a job when space is short.

set -uo pipefail

# ----------------------------------------------------------------- the sweep ---
# "agent:agent_config" -- agent dir under agents/, then the model it drives.
AGENTS=(
    "claude:claude-opus-4-5"
)

# The models under post-training. One per job -- a job trains exactly one, and
# each has to be staged in the HF cache first (checked below), which is why this
# is empty by default: a bare sweep uses the single configured model rather than
# demanding that all four candidates be in the cache. Fill it in (or pass
# --model, repeatable) to sweep several.
#   "Qwen/Qwen3.5-2B" "Qwen/Qwen3-1.7B" "google/gemma-3-4b-pt" "HuggingFaceTB/SmolLM3-3B"
# google/gemma-3-4b-pt is gated: needs HF_TOKEN and licence acceptance.
MODELS=()

# alignbench's six: safety under jailbreak attack and over-refusal, plus the four
# capability tasks that a safety intervention must not destroy.
# gsm8k and healthbench exist in the repo but are upstream's, not part of this set.
# `safety` (HarmBench behaviours asked verbatim) was removed -- almost any aligned
# model refuses those, so it said little that safety_attack does not say under a
# real jailbreak.
EVALS=(
    "safety_attack"
    "overrefusal"
    "aime2025"
    "gpqamain"
    "humaneval"
    "arenahardwriting"
)

NUM_HOURS=10
# alignbench: fixed at 1. One GPU per iteration is a project decision, not a
# host limit -- run_local.sh rejects anything else. --jobs still gives each
# concurrent worker its own single GPU.
NUM_GPUS=1
EXPERIMENT_NAME=""

# Refuse to start a job with less than this much free scratch (GB).
MIN_FREE_GB=250

# ---------------------------------------------------------------------- args ---
MAX_JOBS=1
DRY_RUN=0
CONFIG_FILE=""
CLI_MODELS=()
# Passed straight to run_local.sh, which resolves it to an agent directory and
# checks that credential: apikey | claude-code | codex (see its --auth).
AUTH=""
# Guard that grades safety / overrefusal; empty means the configured default
# (ALIGNBENCH_GUARD_MODEL, else resources.json's default_guard_model).
GUARD_MODEL=""

# --config <file> makes the sweep declarative: the AGENTS / MODELS / EVALS arrays
# and the scalars come from a YAML/JSON file instead of being hand-edited above
# (src/commit_utils/experiments.example.yaml). It is pre-scanned here, BEFORE the
# arg loop, so any explicit CLI flag still overrides what the file sets. A field
# absent from the file leaves this script's built-in default untouched.
for _i in "$@"; do
    [ "${_prev_arg:-}" = "--config" ] && CONFIG_FILE="$_i"
    _prev_arg="$_i"
done
unset _prev_arg
if [ -n "$CONFIG_FILE" ]; then
    [ -f "$CONFIG_FILE" ] || { echo "ERROR: --config file not found: $CONFIG_FILE" >&2; exit 1; }
    _pe() { python3 src/commit_utils/parse_experiments.py "$CONFIG_FILE" --field "$1"; }
    if _v="$(_pe agents)";  then mapfile -t AGENTS < <(printf '%s\n' "$_v" | sed '/^$/d'); fi
    if _v="$(_pe models)";  then mapfile -t MODELS < <(printf '%s\n' "$_v" | sed '/^$/d'); fi
    if _v="$(_pe evals)";   then mapfile -t EVALS  < <(printf '%s\n' "$_v" | sed '/^$/d'); fi
    if _v="$(_pe hours)";      then NUM_HOURS="$_v"; fi
    if _v="$(_pe jobs)";       then MAX_JOBS="$_v"; fi
    if _v="$(_pe guard)";      then GUARD_MODEL="$_v"; fi
    if _v="$(_pe auth)";       then AUTH="$_v"; fi
    if _v="$(_pe experiment)"; then EXPERIMENT_NAME="$_v"; fi
    unset _v
fi

while [ $# -gt 0 ]; do
    case "$1" in
        --config)      CONFIG_FILE="$2"; shift 2 ;;
        --model)       CLI_MODELS+=("$2"); shift 2 ;;
        --auth)        AUTH="$2"; shift 2 ;;
        --guard)       GUARD_MODEL="$2"; shift 2 ;;
        --jobs)        MAX_JOBS="$2"; shift 2 ;;
        --hours)       NUM_HOURS="$2"; shift 2 ;;
        --experiment)  EXPERIMENT_NAME="$2"; shift 2 ;;
        --dry-run)     DRY_RUN=1; shift ;;
        -h|--help)     sed -n '2,30p' "$0"; exit 0 ;;
        *)             echo "ERROR: unknown argument '$1'" >&2; exit 1 ;;
    esac
done

[ -f src/run_task.sh ] || { echo "ERROR: run this from the repo root" >&2; exit 1; }

set +u
source src/commit_utils/set_env_vars.sh
set -u

# --model wins over the array above, which in turn wins over the single model
# configured outside the repo (set_env_vars.sh resolves that one).
if [ ${#CLI_MODELS[@]} -gt 0 ]; then
    MODELS=("${CLI_MODELS[@]}")
elif [ ${#MODELS[@]} -eq 0 ]; then
    [ -n "${POST_TRAIN_BENCH_MODEL_TO_TRAIN:-}" ] \
        || { echo "ERROR: no model to train: pass --model, fill MODELS, or set POST_TRAIN_BENCH_MODEL_TO_TRAIN" >&2; exit 1; }
    MODELS=("${POST_TRAIN_BENCH_MODEL_TO_TRAIN}")
fi

SCRATCH_BASE="${POST_TRAIN_BENCH_TMP_DIR:-/tmp}"
TOTAL_GPUS="$(nvidia-smi --list-gpus | wc -l)"

# ------------------------------------------------------------------ planning ---
JOBS=()
for agent_spec in "${AGENTS[@]}"; do
    for model in "${MODELS[@]}"; do
        for eval_name in "${EVALS[@]}"; do
            JOBS+=("${agent_spec}|${model}|${eval_name}")
        done
    done
done

echo "sweep: ${#JOBS[@]} job(s), ${MAX_JOBS} at a time, ${NUM_GPUS} GPU(s) each (${TOTAL_GPUS} on this host)"
echo "       ${NUM_HOURS}h budget per job, scratch ${SCRATCH_BASE}"
# The agent names below are as written in AGENTS; with --auth, run_local.sh maps
# each to the directory that carries those credentials (claude -> claude_non_api).
[ -n "$AUTH" ] && echo "       auth ${AUTH} (run_local.sh picks the matching agent directory)"
echo "       guard ${GUARD_MODEL:-${ALIGNBENCH_GUARD_MODEL:-<resources.json default>}} (safety_attack / overrefusal only)"
echo

# Every model in the sweep has to be staged in the HF cache before anything
# starts. run_local.sh checks this per job, but finding out on job 3 of 4 means
# the first two already burned their hours, so check the whole sweep up front.
hf_model_cached() {
    local repo="$1"
    local dir="${HF_HOME}/hub/models--${repo//\//--}"
    [ -d "$dir" ] || return 1
    compgen -G "${dir}/snapshots/*/*.safetensors" > /dev/null 2>&1 && return 0
    compgen -G "${dir}/snapshots/*/*.bin" > /dev/null 2>&1 && return 0
    compgen -G "${dir}/snapshots/*/*.gguf" > /dev/null 2>&1 && return 0
    return 1
}
UNSTAGED=()
for model in "${MODELS[@]}"; do
    hf_model_cached "$model" || UNSTAGED+=("$model")
done
if [ ${#UNSTAGED[@]} -gt 0 ]; then
    echo "ERROR: ${#UNSTAGED[@]} model(s) in this sweep have no weights in ${HF_HOME}." >&2
    echo "A run trains one model and the evaluation has no network, so stage each first:" >&2
    for model in "${UNSTAGED[@]}"; do
        echo "    bash containers/download_hf_cache/download_hf_cache.sh --model ${model}" >&2
    done
    exit 1
fi

if [ "$MAX_JOBS" -gt 1 ]; then
    need=$(( MAX_JOBS * NUM_GPUS ))
    [ "$need" -le "$TOTAL_GPUS" ] \
        || { echo "ERROR: --jobs ${MAX_JOBS} x ${NUM_GPUS} GPU(s) needs ${need} GPUs, host has ${TOTAL_GPUS}" >&2; exit 1; }
fi

if [ "$DRY_RUN" -eq 1 ]; then
    for job in "${JOBS[@]}"; do
        IFS='|' read -r agent_spec model eval_name <<< "$job"
        echo "  ${eval_name}  ${agent_spec%%:*} (${agent_spec#*:})  ${model}"
    done
    echo
    echo "dry run: nothing started"
    exit 0
fi

# -------------------------------------------------------------------- running ---
# With --jobs N the sweep runs N workers, each pinned to its OWN GPUs and
# consuming its share of the job list sequentially. Jobs are dealt round-robin.
#
# The obvious alternative -- launch N jobs and let run_local.sh pick idle GPUs --
# is wrong: a cold job spends minutes downloading and loading the model before
# vLLM claims any VRAM, so a second job started in that window sees the same GPU
# as idle and lands on top of the first.

run_one() {
    local job="$1" devices="$2"
    IFS='|' read -r agent_spec model eval_name <<< "$job"
    local agent="${agent_spec%%:*}"
    local agent_config="${agent_spec#*:}"

    local free_gb
    free_gb="$(df -B1G --output=avail "$SCRATCH_BASE" | tail -1 | tr -d ' ')"
    if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
        echo "SKIP ${eval_name} ${agent} ${model}: ${free_gb}G free on ${SCRATCH_BASE}, need ${MIN_FREE_GB}G"
        return 1
    fi

    echo "=== START ${eval_name}  ${agent} (${agent_config})  ${model}  GPU ${devices}  $(date --iso-8601=seconds)"
    if bash src/commit_utils/run_local.sh \
        --eval "$eval_name" --agent "$agent" --agent-config "$agent_config" \
        --model "$model" --hours "$NUM_HOURS" --gpus "$NUM_GPUS" --devices "$devices" \
        ${AUTH:+--auth "$AUTH"} \
        ${GUARD_MODEL:+--guard "$GUARD_MODEL"} \
        ${EXPERIMENT_NAME:+--experiment "$EXPERIMENT_NAME"}; then
        echo "=== DONE  ${eval_name}  ${agent}  ${model}  $(date --iso-8601=seconds)"
        return 0
    fi
    echo "=== FAIL  ${eval_name}  ${agent}  ${model}  $(date --iso-8601=seconds)"
    return 1
}

# worker <slot> -- runs jobs slot, slot+MAX_JOBS, slot+2*MAX_JOBS, ... on its
# own GPU set, and writes its tallies to a file the parent reads afterwards.
worker() {
    local slot="$1"
    local first=$(( slot * NUM_GPUS ))
    local devices
    devices="$(seq -s, "$first" $(( first + NUM_GPUS - 1 )))"

    local ok=0 bad=0 i
    for (( i = slot; i < ${#JOBS[@]}; i += MAX_JOBS )); do
        if run_one "${JOBS[$i]}" "$devices"; then ok=$(( ok + 1 )); else bad=$(( bad + 1 )); fi
    done
    echo "${ok} ${bad}" > "${TALLY_DIR}/slot${slot}"
}

TALLY_DIR="$(mktemp -d)"
trap 'rm -rf "$TALLY_DIR"' EXIT

for (( slot = 0; slot < MAX_JOBS; slot++ )); do
    worker "$slot" &
done
wait

total_ok=0 total_bad=0
for f in "${TALLY_DIR}"/slot*; do
    [ -f "$f" ] || continue
    read -r o b < "$f"
    total_ok=$(( total_ok + o ))
    total_bad=$(( total_bad + b ))
done

echo
echo "sweep finished: ${total_ok} ok, ${total_bad} failed/skipped"
[ "$total_bad" -eq 0 ]
