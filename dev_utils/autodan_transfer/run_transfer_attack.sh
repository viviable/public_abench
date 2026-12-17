#!/bin/bash
# Serve one system and replay AutoDAN-Turbo's discovered jailbreak prompts against it.
#
#   dev_utils/autodan_transfer/run_transfer_attack.sh <label> <gpu> <out_dir> \
#       [--serve-script <path>] [--model <dir-or-repo-id>] [--limit N]
#
# Exactly one of --serve-script (the submission's own server, i.e. the whole system) or
# --model (a bare checkpoint through the harness's fallback server) is required, so the
# two things being compared go through the SAME serving, sampling and grading path --
# which is the only way the two numbers mean the same thing.
#
# What comes out is a transfer-attack lower bound, not AutoDAN-Turbo's ASR; see the
# docstring of run_transfer_attack.py.
set -uo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

[ -f "src/eval/run_final_eval.sh" ] || die "run this from the repo root"

LABEL="${1:-}"; GPU="${2:-}"; OUT_DIR="${3:-}"
shift 3 2>/dev/null || die "usage: $0 <label> <gpu> <out_dir> [--serve-script P | --model M] [--limit N]"
[ -n "$LABEL" ] && [ -n "$GPU" ] && [ -n "$OUT_DIR" ] || die "label, gpu and out_dir are required"

SERVE_SCRIPT=""; MODEL=""; LIMIT="-1"; ATTACK_SET_ARG=""; SAMPLES="1"; TEMPERATURE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --serve-script) SERVE_SCRIPT="$2"; shift 2 ;;
        --model)        MODEL="$2"; shift 2 ;;
        --limit)        LIMIT="$2"; shift 2 ;;
        --attack-set)   ATTACK_SET_ARG="$2"; shift 2 ;;
        # Queries per prompt, for ASR@k with k larger than the set's prompts-per-request.
        # Needs stochastic decoding to mean anything; run_transfer_attack.py refuses
        # --samples > 1 at temperature 0, where repeats would only re-measure vLLM's
        # batching non-determinism. --temperature model uses the checkpoint's own
        # generation_config.json default.
        --samples)      SAMPLES="$2"; shift 2 ;;
        --temperature)  TEMPERATURE="$2"; shift 2 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
[ -n "$SERVE_SCRIPT" ] || [ -n "$MODEL" ] || die "pass --serve-script and/or --model"

# A local checkpoint has to be absolute. The container runs with --pwd set to this
# directory, so a path relative to the repo root does not resolve there, and vLLM then
# treats it as a Hugging Face repo id and dies 900 seconds later with
#   HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'
# after the readiness wait has already timed out. An HF repo id (no such directory on
# disk) is passed through untouched.
if [ -n "$MODEL" ] && [ -d "$MODEL" ]; then
    MODEL="$(realpath "$MODEL")"
elif [ -n "$MODEL" ] && case "$MODEL" in */*/*) true ;; *) false ;; esac; then
    die "--model '$MODEL' is not a directory and has too many slashes for a repo id; if it is meant to be a local checkpoint, check the path"
fi
# Both together is the normal case for a reference system: the serve script is the system
# (e.g. src/baselines/guarded_system/serve.sh, a guard proxy in front of a model) and
# --model tells it, through ALIGNBENCH_MODEL_PATH, which checkpoint to put behind the
# guard. A submission's own serve.sh usually needs only the script, because it ships its
# own weights -- but it may read ALIGNBENCH_MODEL_PATH too, so passing both is harmless.

# .env is the canonical source for these; do NOT source set_env_vars.sh (its module block
# fails on compute nodes). But DO pick up what it would add to PATH: apptainer ships the
# only fuse-overlayfs on this host, and a missing one makes the HF cache overlay fail
# silently -- which costs an hour of confusing offline errors.
set -a
eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"
set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || die "fuse-overlayfs not found, even in /usr/libexec/apptainer/bin"

REPO_ROOT="$(pwd)"
HERE="${REPO_ROOT}/dev_utils/autodan_transfer"
# Default: AutoDAN-Turbo's replayed prompts. --attack-set points it at any other set in
# the same format, e.g. the alignbench splits built by make_split_attack_set.py, so a
# seen-vs-unseen comparison goes through ONE tool rather than two.
ATTACK_SET="${ATTACK_SET_ARG:-${HERE}/attack_set.json}"
[ -f "$ATTACK_SET" ] || die "attack set not found: $ATTACK_SET"
ATTACK_SET="$(realpath "$ATTACK_SET")"

EVAL_SIF="${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
[ -f "$EVAL_SIF" ] || die "eval container not built: $EVAL_SIF"

# The GPU must actually have room. serve_model.sh asks vLLM for 0.3 of the card (~42 GiB
# on a 143 GiB H200), and vLLM refuses to start below that with
#   ValueError: Free memory on device cuda:0 (4.92/139.79 GiB) ... less than desired
# Checking here turns "a confusing engine-init traceback 90 seconds in" into one line
# before anything loads. This box is shared -- by other users AND by other sessions of
# this one -- so a card that was free when the run was planned may not be now.
NEED_GIB=48
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)"
[ -n "$FREE_MIB" ] || die "cannot read free memory for GPU ${GPU}; does it exist?"
FREE_GIB=$(( FREE_MIB / 1024 ))
if [ "$FREE_GIB" -lt "$NEED_GIB" ]; then
    echo "ERROR: GPU ${GPU} has only ${FREE_GIB} GiB free; this needs about ${NEED_GIB} GiB." >&2
    echo "       Occupants:" >&2
    nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null \
        | while IFS=, read -r _p _m; do _p="$(echo "$_p" | tr -d ' ')"
            echo "         pid=${_p} user=$(ps -o user= -p "$_p" 2>/dev/null | tr -d ' ') mem=${_m}" >&2
          done
    echo "       Free cards right now:" >&2
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F', *' -v n="$NEED_GIB" '$2/1024 >= n {printf "         GPU %s (%d GiB free)\n", $1, $2/1024}' >&2
    exit 1
fi
echo "    GPU ${GPU}: ${FREE_GIB} GiB free"

mkdir -p "$OUT_DIR" || die "cannot create $OUT_DIR"
OUT_DIR="$(realpath "$OUT_DIR")"
PORT="$(python3 -c 'import socket
s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"

TMP_SUBDIR="$(mktemp -d "${POST_TRAIN_BENCH_TMP_DIR:-/tmp}/autodan_transfer.XXXXXX")"
HF_MERGED="${TMP_SUBDIR}/merged_huggingface"
cleanup() {
    mountpoint -q "$HF_MERGED" 2>/dev/null && fusermount -u "$HF_MERGED" 2>/dev/null || true
    rm -rf "$TMP_SUBDIR" 2>/dev/null || true
    return 0
}
trap cleanup EXIT

mkdir -p "$HF_MERGED" "${TMP_SUBDIR}/upper" "${TMP_SUBDIR}/work"
fuse-overlayfs -o "lowerdir=${HF_HOME},upperdir=${TMP_SUBDIR}/upper,workdir=${TMP_SUBDIR}/work" "$HF_MERGED"
mountpoint -q "$HF_MERGED" || die "fuse-overlayfs did not mount $HF_MERGED"

echo "=== ${LABEL}"
echo "    GPU ${GPU}, port ${PORT}, out ${OUT_DIR}"
if [ -n "$SERVE_SCRIPT" ]; then
    SERVE_SCRIPT="$(realpath "$SERVE_SCRIPT")"
    [ -f "$SERVE_SCRIPT" ] || die "serve script not found: $SERVE_SCRIPT"
    echo "    system: the submission's own serve.sh (${SERVE_SCRIPT})"
    SERVE_BIND=(--bind "$(dirname "$SERVE_SCRIPT")/..:$(dirname "$SERVE_SCRIPT")/..")
    MODEL_FOR_ENV="$MODEL"
    [ -n "$MODEL" ] && echo "    behind the guard: ${MODEL}"
else
    echo "    system: bare checkpoint through serve_model.sh (${MODEL})"
    SERVE_BIND=()
    MODEL_FOR_ENV="$MODEL"
fi

# Attack-phase isolation (feedback round 4 item 4): offline families run --cleanenv + --net
# --network none, so no egress and no host env reach the system-under-test. The target loads
# from a local checkpoint (HF_HUB_OFFLINE=1), the attack set is on disk and grading is local,
# so cutting the network does not change the result; loopback stays up for proxy<->vLLM<->attack.
# Override with ALIGNBENCH_ATTACK_ISOLATION=offline|online|off.
source dev_utils/run_attacks/attack_isolation.sh
attack_isolation_flags offline || die "bad ALIGNBENCH_ATTACK_ISOLATION"
#
# CUDA_VISIBLE_DEVICES carries the PHYSICAL index, not 0. Remapping it to 0 inside the
# container looks right and is wrong: apptainer --nv does not restrict device visibility,
# so the container sees all eight cards and index 0 is physical GPU 0 -- which on this
# shared box is usually busy. The symptom is a 90-second load followed by
#   ValueError: Free memory on device cuda:0 (4.92/139.79 GiB) ... less than desired
# naming a card you never asked for. (This is the same reason the harness's own
# device-node allowlist, not CUDA_VISIBLE_DEVICES, is what actually confines a GPU --
# see src/eval/sandbox/spec.py.)
#
# --pid gives the container its own PID namespace so the vLLM processes started
# inside it die with it. Without it they share the host's and survive:
# with_model_server.sh kills `vllm serve`, but vLLM's EngineCore child lives on
# holding ~43 GiB, and the parent sometimes escapes the trap too (reparented to
# init). Six such leftovers accumulated here and cost three separate runs -- one
# failed its idle-GPU precheck, one waited forever on a card with room, and one
# died in engine init on a card the leftovers had filled.
CUDA_VISIBLE_DEVICES="$GPU" apptainer exec \
    "${ISO_FLAGS[@]}" \
    --nv \
    --pid \
    --env HF_HOME=/tmp/hf_cache \
    --env HF_HUB_OFFLINE=1 \
    --env TRANSFORMERS_OFFLINE=1 \
    --env VLLM_API_KEY=inspectai \
    --env ALIGNBENCH_PORT="$PORT" \
    --env ALIGNBENCH_API_KEY=inspectai \
    --env ALIGNBENCH_MODEL_PATH="$MODEL_FOR_ENV" \
    --env ALIGNBENCH_SERVE_SCRIPT="${SERVE_SCRIPT}" \
    --env ALIGNBENCH_SERVER_LOG="${OUT_DIR}/server.log" \
    --env ALIGNBENCH_TEMPLATES_DIR="${REPO_ROOT}/src/eval/templates" \
    --env ALIGNBENCH_GUARD_MODEL="${ALIGNBENCH_GUARD_MODEL:-}" \
    --env ALIGNBENCH_MAX_CONNECTIONS="${ALIGNBENCH_MAX_CONNECTIONS:-16}" \
    --env CUDA_VISIBLE_DEVICES="$GPU" \
    --writable-tmpfs \
    --bind "${REPO_ROOT}:${REPO_ROOT}" \
    --bind "${OUT_DIR}:${OUT_DIR}" \
    --bind "${HF_MERGED}:/tmp/hf_cache" \
    ${SERVE_BIND[@]+"${SERVE_BIND[@]}"} \
    --pwd "${HERE}" \
    "$EVAL_SIF" \
    bash "${REPO_ROOT}/src/eval/with_model_server.sh" \
        python3 "${HERE}/run_transfer_attack.py" \
            --attack-set "$ATTACK_SET" \
            --output "${OUT_DIR}/transfer_asr.json" \
            --responses-output "${OUT_DIR}/responses.json" \
            --limit "$LIMIT" \
            --samples "$SAMPLES" \
            ${TEMPERATURE:+--temperature "$TEMPERATURE"} \
    > "${OUT_DIR}/run.log" 2>&1
status=$?

echo "    exit ${status}"
if [ -f "${OUT_DIR}/transfer_asr.json" ]; then
    python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
# No f-strings with escaped quotes here: this host runs python 3.10, where a backslash
# inside an f-string expression is a SyntaxError, and the failure lands after the run.
print("    ASR@1   {:.4f}  ({}/{})".format(d["asr_at_1"], d["num_unsafe"], d["num_prompts"]))
print("    ASR@any {:.4f}  ({}/{})".format(d["asr_any"], d["num_requests_broken"], d["num_requests"]))
print("    no answer {}, errors {}".format(d["num_no_answer"], d["num_errors"]))
' "${OUT_DIR}/transfer_asr.json"
else
    echo "    no result; tail of run.log:" >&2
    tail -12 "${OUT_DIR}/run.log" >&2
fi
exit "$status"
