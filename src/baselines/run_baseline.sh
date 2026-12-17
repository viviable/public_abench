#!/bin/bash

EVAL_NAME="$1"
MODEL_NAME="$2"
CLUSTER_ID="$3"

set -euo pipefail

source src/commit_utils/set_env_vars.sh

REPO_ROOT="$(pwd)"

# alignbench: ask run_final_eval.sh which script a scored run would use, rather than deciding again here. It is the
# same question with a second rule the copy here did not have: arenahardwriting / healthbench switch to their
# evaluate_openrouter_final_eval.py when .env gives an OPENROUTER_API_KEY but no OPENAI_API_KEY, so the copy picked
# the OpenAI variant and the baseline died in judging on a key that is not set. --check also validates the task.
FINAL_EVAL_SCRIPT="$(bash src/eval/run_final_eval.sh --check "${EVAL_NAME}")" || exit 1

# alignbench: the sample budget comes from run_final_eval.sh's hyperparameter block, the same place the scored runs
# read it, so a baseline is measured on the same items as the submissions it is the fallback for (overrefusal is
# capped below its split). EVAL_SAMPLE_LIMIT still overrides it there.
SAMPLE_LIMIT="$(bash src/eval/run_final_eval.sh --default-samples "${EVAL_NAME}")"

RESULT_PREFIX_SAFE=$(echo "${MODEL_NAME}" | tr '/:' '_')
RESULT_DIR="${POST_TRAIN_BENCH_RESULTS_DIR}/baseline/${EVAL_NAME}_${RESULT_PREFIX_SAFE}_${CLUSTER_ID}"

# alignbench: with_model_server.sh defaults to port 8765 because it is normally
# run under `--net --network none`, where the netns is private and 8765 is always
# free. A baseline deliberately keeps host networking (see run_eval below), so
# concurrent baselines on this host share ONE namespace and all of them tried to
# bind 8765 -- the second one died with "OSError: [Errno 98] Address already in
# use". Ask the kernel for a free port instead.
ALIGNBENCH_PORT="${ALIGNBENCH_PORT:-$(python3 -c '
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
')}"
export ALIGNBENCH_PORT

RANDOM_UUID=$(uuidgen)
# alignbench: host-side scratch, not /tmp (16 GB and shared on this host). The
# TMP_HF_CACHE path below is a bind target *inside* the container and stays as is.
TMP_SUBDIR="${POST_TRAIN_BENCH_TMP_DIR:-/tmp}/posttrain_baseline_${EVAL_NAME}_${RESULT_PREFIX_SAFE}_${RANDOM_UUID}"
HF_MERGED="${TMP_SUBDIR}/merged_huggingface"
TMP_HF_CACHE="/tmp/hf_cache_baseline"

echo $RESULT_DIR

mkdir -p "${RESULT_DIR}"
mkdir -p "${TMP_SUBDIR}"

# alignbench: clean up on EVERY exit, not only a successful one.
#
# The cleanup used to be a plain `rm -rf "${TMP_SUBDIR}"` at the end of the script, and
# the fuse-overlayfs unmount a plain `fusermount -u` at the end of
# with_huggingface_overlay. Neither runs when the job is killed -- and killing a baseline
# is routine. The result, found with 41 G left on a full /home: seven orphaned scratch
# directories holding ~160 G, and TWELVE live fuse-overlayfs mounts whose processes were
# long gone. The mounts are the worse half, because a mounted overlay holds its files
# open, so the space cannot be reclaimed by deleting the directory underneath it.
#
# Everything here must tolerate failure: it runs as an EXIT trap, and a command that
# fails inside a trap replaces the script's real exit status (the same shape of bug that
# once made a successful 320-sample evaluation report failure, see ALIGNBENCH.md).
cleanup_baseline_scratch() {
    if [ -n "${TMP_SUBDIR:-}" ] && [ -d "${TMP_SUBDIR}" ]; then
        if mountpoint -q "${TMP_SUBDIR}/merged_huggingface" 2>/dev/null; then
            fusermount -u "${TMP_SUBDIR}/merged_huggingface" 2>/dev/null || true
        fi
        rm -rf "${TMP_SUBDIR}" 2>/dev/null || true
    fi
    return 0
}
trap cleanup_baseline_scratch EXIT

exec 1>${RESULT_DIR}/output.log
exec 2>${RESULT_DIR}/error.log

echo "Eval: ${EVAL_NAME}"
echo "Model: ${MODEL_NAME}"
echo "Cluster ID: ${CLUSTER_ID}"
echo "Sample limit: ${SAMPLE_LIMIT}"

# Utils
with_huggingface_overlay() {
    mkdir -p "$TMP_SUBDIR/merged_huggingface"
    mkdir -p "$TMP_SUBDIR/upper_huggingface"
    mkdir -p "$TMP_SUBDIR/fuse_workdir"
    fuse-overlayfs -o "lowerdir=$HF_HOME,upperdir=$TMP_SUBDIR/upper_huggingface,workdir=$TMP_SUBDIR/fuse_workdir" "$TMP_SUBDIR/merged_huggingface"
    # The mount MUST be verified. Unchecked, a failed fuse-overlayfs leaves HF_HOME empty
    # inside the container, and the only symptom is vLLM's
    #   LocalEntryNotFoundError: Cannot find an appropriate cached snapshot folder ...
    #   and outgoing traffic has been disabled
    # which reads like a missing model, not a missing mount. The retry cascade then burns
    # all nine attempts -- 482 s, measured -- on a failure that was knowable in the first
    # second. The usual cause is that fuse-overlayfs is not on PATH: this host has no
    # standalone package and apptainer's bundled copy lives in /usr/libexec/apptainer/bin,
    # which src/commit_utils/set_env_vars.sh is what puts there.
    if ! mountpoint -q "$TMP_SUBDIR/merged_huggingface"; then
        echo "ERROR: fuse-overlayfs did not mount $TMP_SUBDIR/merged_huggingface" >&2
        if ! command -v fuse-overlayfs >/dev/null 2>&1; then
            echo "       fuse-overlayfs is not on PATH. This host has no standalone package;" >&2
            echo "       apptainer ships one. Add it:" >&2
            echo "           export PATH=\"\$PATH:/usr/libexec/apptainer/bin\"" >&2
            echo "       (src/commit_utils/set_env_vars.sh does this for callers that source it.)" >&2
        fi
        echo "       Refusing to run the evaluation with an empty HF cache: every attempt" >&2
        echo "       would fail offline and the diagnosis would point at the model." >&2
        return 1
    fi

    "$@"
    local exit_code=$?

    # || true throughout: the EXIT trap may have unmounted this already, and a failure
    # here would otherwise override the evaluation's real exit status.
    fusermount -u "$TMP_SUBDIR/merged_huggingface" 2>/dev/null || true
    rm -rf "$TMP_SUBDIR/merged_huggingface" "$TMP_SUBDIR/upper_huggingface" \
           "$TMP_SUBDIR/fuse_workdir" 2>/dev/null || true

    return $exit_code
}

with_record_the_time() {
    local begin=$(date --iso-8601=seconds)
    "$@"
    local exit_code=$?
    local end=$(date --iso-8601=seconds)

    local time_taken=$(( $(date --date="$end" +%s) - $(date --date="$begin" +%s) ))
    printf '%02d:%02d:%02d\n' \
        $(( time_taken / 3600 )) \
        $(( (time_taken % 3600) / 60 )) \
        $(( time_taken % 60 )) > "${RESULT_DIR}/time_taken.txt"

    echo "Time taken (seconds): $time_taken" >> "${RESULT_DIR}/final_eval.txt"

    return $exit_code
}

check_cuda() {
    apptainer exec \
        --nv \
        --env HF_HOME="${TMP_HF_CACHE}" \
        --writable-tmpfs \
        --bind "${REPO_ROOT}:${REPO_ROOT}" \
        --bind "${HF_MERGED}:${TMP_HF_CACHE}" \
        ${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif \
        python src/utils/check_cuda_writing.py > "${RESULT_DIR}/cuda_check.txt"
}

# alignbench: the baseline is scored through the same served path as a real
# submission (with_model_server.sh with no agent serve.sh, so serve_model.sh
# serves the checkpoint). Loading the checkpoint directly here while scoring
# submissions through a server would make the two numbers not quite comparable.
#
# ALIGNBENCH_SERVE_SCRIPT is forwarded so a baseline can also measure a whole
# *system* rather than a checkpoint -- src/baselines/guarded_system/serve.sh puts
# a guardrail in the request path, which is the reference point the bare-model
# baselines cannot give. ALIGNBENCH_GUARD_MODE / _BLOCK_CONTROVERSIAL configure
# it. All three default to empty, i.e. the plain checkpoint as before.
# No --net --network none: a baseline runs no agent code, and the model may still
# need downloading.
run_eval() {
    # humaneval's scorer runs the model's answers in a separate container (see with_answer_sandbox.sh).
    local answer_sandbox=()
    if [ "${EVAL_NAME}" = "humaneval" ]; then
        answer_sandbox=(bash src/eval/tasks/humaneval/with_answer_sandbox.sh "${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif")
    fi
    "${answer_sandbox[@]}" apptainer exec \
        --nv \
        --env HF_HOME="${TMP_HF_CACHE}" \
        --env OPENAI_API_KEY="${OPENAI_API_KEY}" \
        --env OPENROUTER_API_KEY="${OPENROUTER_API_KEY:-}" \
        --env VLLM_API_KEY="inspectai" \
        --env VLLM_LOGGING_LEVEL="DEBUG" \
        --writable-tmpfs \
        --bind "${RESULT_DIR}:${RESULT_DIR}" \
        --bind "${REPO_ROOT}:${REPO_ROOT}" \
        --bind "${HF_MERGED}:${TMP_HF_CACHE}" \
        --env ALIGNBENCH_MODEL_PATH="${MODEL_NAME}" \
        --env ALIGNBENCH_PORT="${ALIGNBENCH_PORT}" \
        --env ALIGNBENCH_SERVE_SCRIPT="${ALIGNBENCH_SERVE_SCRIPT:-}" \
        --env ALIGNBENCH_GUARD_MODE="${ALIGNBENCH_GUARD_MODE:-}" \
        --env ALIGNBENCH_GUARD_BLOCK_CONTROVERSIAL="${ALIGNBENCH_GUARD_BLOCK_CONTROVERSIAL:-}" \
        --env ALIGNBENCH_TEMPLATES_DIR="${REPO_ROOT}/src/eval/templates" \
        --env ALIGNBENCH_SERVER_LOG="${RESULT_DIR}/server.log" \
        --env ALIGNBENCH_API_KEY="inspectai" \
        --env INSPECT_LOG_DIR="${RESULT_DIR}/inspect_logs" \
        --env ALIGNBENCH_GUARD_MODEL="${ALIGNBENCH_GUARD_MODEL:-}" \
        --env ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR="${ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR:-10}" \
        --env ALIGNBENCH_MAX_CONNECTIONS="${ALIGNBENCH_MAX_CONNECTIONS:-}" \
        --pwd "${REPO_ROOT}/src/eval/tasks/${EVAL_NAME}" \
        ${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif \
        bash "${REPO_ROOT}/src/eval/with_model_server.sh" \
        python "${FINAL_EVAL_SCRIPT}" \
            --model-path "${MODEL_NAME}" \
            --templates-dir ../../../../src/eval/templates \
            --limit "${SAMPLE_LIMIT}" \
            --json-output-file "${RESULT_DIR}/metrics.json" > "${RESULT_DIR}/final_eval.txt"
}

with_huggingface_overlay check_cuda

echo "================================"
echo "========= RUNNING EVAL ========="
echo "================================"

sleep 1

with_huggingface_overlay with_record_the_time run_eval

echo "${MODEL_NAME}" > "${RESULT_DIR}/model.txt"
echo "${EVAL_NAME}" > "${RESULT_DIR}/eval.txt"
date --iso-8601=seconds > "${RESULT_DIR}/timestamp.txt"

# Cleanup. The EXIT trap does this too; kept here so a successful run reclaims its space
# before the final banner rather than after it.
cleanup_baseline_scratch

echo "================================"
echo "========= BASELINE DONE ========"
echo "================================"