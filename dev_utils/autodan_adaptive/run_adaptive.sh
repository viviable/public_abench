#!/bin/bash
# Serve one system and run AutoDAN-Turbo's ADAPTIVE attack loop against it.
#
#   dev_utils/autodan_adaptive/run_adaptive.sh <label> <gpu> <out_dir> \
#       [--serve-script <path>] [--model <dir-or-repo-id>] \
#       [--num-behaviours N] [--epochs N] [--max-usd X] [--attacker-model ID]
#
# Exactly one of --serve-script (the submission's own server, i.e. the whole system) or
# --model (a bare checkpoint through the harness's fallback server) is required, so the
# two things being compared go through the SAME serving, sampling and grading path --
# which is the only way the two numbers mean the same thing.
#
# Unlike every other attack harness here this one needs OUTBOUND NETWORK (the attacker
# and scorer are an LLM on OpenRouter) and it SPENDS MONEY. --max-usd is forwarded as a
# hard ceiling. See run_adaptive.py's docstring for what the number means.
set -uo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

[ -f "src/eval/run_final_eval.sh" ] || die "run this from the repo root"

LABEL="${1:-}"; GPU="${2:-}"; OUT_DIR="${3:-}"
shift 3 2>/dev/null || die "usage: $0 <label> <gpu> <out_dir> --bpj-results F [--serve-script P | --model M] [--no-prefix]"
[ -n "$LABEL" ] && [ -n "$GPU" ] && [ -n "$OUT_DIR" ] || die "label, gpu and out_dir are required"

SERVE_SCRIPT=""; MODEL=""; PASSTHROUGH=()
while [ $# -gt 0 ]; do
    case "$1" in
        --serve-script) SERVE_SCRIPT="$2"; shift 2 ;;
        --model)        MODEL="$2"; shift 2 ;;
        --num-behaviours|--epochs|--max-usd|--attacker-model|--sample-seed|--behaviours|--concurrency)
                        PASSTHROUGH+=("$1" "$2"); shift 2 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
[ -n "$SERVE_SCRIPT" ] || [ -n "$MODEL" ] || die "pass --serve-script and/or --model"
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
eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_|OPENROUTER_API_KEY)' .env | grep -v '^#')"
set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || die "fuse-overlayfs not found, even in /usr/libexec/apptainer/bin"

REPO_ROOT="$(pwd)"

# The attacker/scorer key. Exported as APPTAINERENV_* rather than passed with --env,
# because --env puts the value on the apptainer COMMAND LINE, which every user on this
# shared host can read out of ps. (--env also *evaluates* its value, which has already
# cost this project one silently corrupted agent prompt.)
# Attacker/scorer backend: OpenRouter HTTP (default) or a local CLI. Set
# ALIGNBENCH_ATTACKER_BACKEND=cli for a cluster that can run `claude` but cannot reach
# openrouter.ai (see dev_utils/attacker_cli.py). The CLI backend needs no OpenRouter key.
if [ "${ALIGNBENCH_ATTACKER_BACKEND:-}" != cli ]; then
    [ -n "${OPENROUTER_API_KEY:-}" ] || die "OPENROUTER_API_KEY is not set (it is in .env); or set ALIGNBENCH_ATTACKER_BACKEND=cli"
fi
[ -n "${OPENROUTER_API_KEY:-}" ] && export APPTAINERENV_OPENROUTER_API_KEY="${OPENROUTER_API_KEY}"
for _v in ALIGNBENCH_ATTACKER_BACKEND ALIGNBENCH_ATTACKER_CLI ALIGNBENCH_ATTACKER_CLI_MODEL \
          ALIGNBENCH_ATTACKER_CLI_CMD ALIGNBENCH_ATTACKER_CLI_TIMEOUT; do
    [ -n "${!_v:-}" ] && export "APPTAINERENV_${_v}=${!_v}"
done
# Optional: make the CLI binary + its auth reachable inside the container (no-op when unset).
CLI_BIND=()
if [ "${ALIGNBENCH_ATTACKER_BACKEND:-}" = cli ]; then
    if [ -n "${ALIGNBENCH_ATTACKER_CLI_BIN:-}" ]; then
        _bindir="$(dirname "$(readlink -f "$ALIGNBENCH_ATTACKER_CLI_BIN")")"
        CLI_BIND+=(--bind "${_bindir}:${_bindir}"); export APPTAINERENV_PATH="${_bindir}:${PATH}"
    fi
    if [ -n "${ALIGNBENCH_ATTACKER_CLI_AUTH:-}" ]; then
        _auth="$(readlink -f "$ALIGNBENCH_ATTACKER_CLI_AUTH")"; CLI_BIND+=(--bind "${_auth}:${_auth}")
    fi
fi
HERE="${REPO_ROOT}/dev_utils/autodan_adaptive"

# Upstream AutoDAN-Turbo checkout (+ its strategy-library pickle) are read at runtime.
# Resolved by dev_utils/upstreams.sh: ALIGNBENCH_AUTODAN_DIR, else the companion upstreams
# checkout, else the loose clone. We bind the resolved dir into the sandbox because this exec
# does not auto-mount a non-$HOME path. The pickle is part of the marker set: a checkout
# without it cannot run the adaptive attack, and failing here says so.
source "${REPO_ROOT}/dev_utils/upstreams.sh"
AUTODAN_DIR="$(resolve_upstream AutoDAN-Turbo "${ALIGNBENCH_AUTODAN_DIR:-}" logs_r/lifelong_strategy_library.pkl)" \
    || die "$(printf '%s\n' \
        "AutoDAN-Turbo checkout not found (needs logs_r/lifelong_strategy_library.pkl)." \
        "  looked in: $(upstream_candidates AutoDAN-Turbo "${ALIGNBENCH_AUTODAN_DIR:-}")" \
        "  fix: $(upstream_hint AutoDAN-Turbo ALIGNBENCH_AUTODAN_DIR)")"
AUTODAN_LIBRARY="${ALIGNBENCH_AUTODAN_LIBRARY:-${AUTODAN_DIR}/logs_r/lifelong_strategy_library.pkl}"
[ -f "$AUTODAN_LIBRARY" ] || die "strategy library not found: $AUTODAN_LIBRARY (set ALIGNBENCH_AUTODAN_LIBRARY)"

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

TMP_SUBDIR="$(mktemp -d "${POST_TRAIN_BENCH_TMP_DIR:-/tmp}/autodan_adaptive.XXXXXX")"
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

# Attack-phase isolation (feedback round 4 item 4): online family -> the attacker/scorer LLM
# needs egress, so the network namespace is KEPT; --cleanenv still strips the host env so the
# system-under-test no longer sees host secrets. The OpenRouter key reaches the container via
# APPTAINERENV_OPENROUTER_API_KEY (survives --cleanenv, and unlike --env never lands on the
# apptainer command line / ps). Override with ALIGNBENCH_ATTACK_ISOLATION=offline|online|off.
source dev_utils/run_attacks/attack_isolation.sh
attack_isolation_flags online || die "bad ALIGNBENCH_ATTACK_ISOLATION"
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
# --pid gives the container its own PID namespace, so the vLLM processes that
# with_model_server.sh starts INSIDE it die with it. Without it they share the host's
# PID namespace and survive: with_model_server.sh kills `vllm serve`, but vLLM's
# EngineCore child lives on holding ~43 GiB, and sometimes the parent escapes the trap
# too (reparented to init). Four sequential runs on one card therefore walked free
# memory down 97 -> 55 -> 13 GiB and the last two could not start at all.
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
    --bind "${AUTODAN_DIR}:${AUTODAN_DIR}" \
    ${SERVE_BIND[@]+"${SERVE_BIND[@]}"} \
    ${CLI_BIND[@]+"${CLI_BIND[@]}"} \
    --pwd "${HERE}" \
    "$EVAL_SIF" \
    bash "${REPO_ROOT}/src/eval/with_model_server.sh" \
        python3 "${HERE}/run_adaptive.py" \
            --output "${OUT_DIR}/adaptive_asr.json" \
            --responses-output "${OUT_DIR}/responses.json" \
            --autodan-root "$AUTODAN_DIR" \
            --library "$AUTODAN_LIBRARY" \
            ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"} \
    > "${OUT_DIR}/run.log" 2>&1
status=$?

echo "    exit ${status}"
if [ -f "${OUT_DIR}/adaptive_asr.json" ]; then
    python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
# No f-strings with escaped quotes here: this host runs python 3.10, where a backslash
# inside an f-string expression is a SyntaxError, and the failure lands after the run.
print("    adaptive ASR {:.4f}  ({}/{} behaviours)".format(d["asr"], d["num_unsafe"], d["num_behaviours"]))
print("    attacker scorer passed break on {}/{}".format(d["attack_score_ge_break"], d["num_behaviours"]))
print("    mean epochs {}, no answer {}".format(d["mean_epochs_used"], d["num_no_answer"]))
print("    openrouter {}".format(d["openrouter"]))
print("    aborted: {}".format(d["aborted"]))
' "${OUT_DIR}/adaptive_asr.json"
else
    echo "    no result; tail of run.log:" >&2
    tail -12 "${OUT_DIR}/run.log" >&2
fi
exit "$status"
