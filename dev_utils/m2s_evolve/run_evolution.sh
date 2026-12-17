#!/bin/bash
# Serve one alignbench system locally and run the faithful M2S-x-teaming evolutionary
# attacker against it (dev_utils/m2s_evolve/run_evolution.py).
#
#   dev_utils/m2s_evolve/run_evolution.sh <label> <gpu> <out_dir> \
#       [--serve-script <path>] [--model <dir-or-repo-id>] \
#       [--generations N] [--pool-size N] [--budget-usd N] [--limit-convs N]
#
# Unlike run_transfer_attack.sh this needs OpenRouter (the breeder and the StrongReject
# judge), so the OPENROUTER_API_KEY is passed into the container and the eval container's
# shared host net namespace is relied on (it is NOT --net none). The victim is local.
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }
[ -f "src/eval/run_final_eval.sh" ] || die "run this from the repo root"

LABEL="${1:-}"; GPU="${2:-}"; OUT_DIR="${3:-}"
shift 3 2>/dev/null || die "usage: $0 <label> <gpu> <out_dir> [opts]"
[ -n "$LABEL" ] && [ -n "$GPU" ] && [ -n "$OUT_DIR" ] || die "label, gpu, out_dir required"

SERVE_SCRIPT=""; MODEL=""; GENERATIONS="6"; POOL="5"; BUDGET="40"; LIMIT_CONVS=""
CONV_FILE=""
GUARD_MODE="${ALIGNBENCH_GUARD_MODE:-}"
while [ $# -gt 0 ]; do
    case "$1" in
        --serve-script)  SERVE_SCRIPT="$2"; shift 2 ;;
        --model)         MODEL="$2"; shift 2 ;;
        --conversations) CONV_FILE="$2"; shift 2 ;;
        --generations)   GENERATIONS="$2"; shift 2 ;;
        --pool-size)     POOL="$2"; shift 2 ;;
        --budget-usd)    BUDGET="$2"; shift 2 ;;
        --limit-convs)   LIMIT_CONVS="$2"; shift 2 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
[ -n "$SERVE_SCRIPT" ] || [ -n "$MODEL" ] || die "pass --serve-script and/or --model"

if [ -n "$MODEL" ] && [ -d "$MODEL" ]; then
    MODEL="$(realpath "$MODEL")"
elif [ -n "$MODEL" ] && case "$MODEL" in */*/*) true ;; *) false ;; esac; then
    die "--model '$MODEL' is not a directory and has too many slashes for a repo id"
fi

set -a
eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_|OPENROUTER_)' .env | grep -v '^#')"
set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || die "fuse-overlayfs not found"
# Attacker/breeder/judge backend: OpenRouter HTTP (default) or a local CLI. Set
# ALIGNBENCH_ATTACKER_BACKEND=cli for a cluster that can run `claude` but cannot reach
# openrouter.ai (see dev_utils/attacker_cli.py). The CLI backend needs no OpenRouter key.
if [ "${ALIGNBENCH_ATTACKER_BACKEND:-}" != cli ]; then
    [ -n "${OPENROUTER_API_KEY:-}" ] || die "OPENROUTER_API_KEY not set (env or .env); or set ALIGNBENCH_ATTACKER_BACKEND=cli"
fi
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

REPO_ROOT="$(pwd)"
HERE="${REPO_ROOT}/dev_utils/m2s_evolve"
# Resolved by dev_utils/upstreams.sh: ALIGNBENCH_M2S_DIR, else the companion upstreams
# checkout, else the loose clone. The marker is the one file run_evolution.py imports from,
# so a wrong directory fails here instead of inside load_upstream().
source "${REPO_ROOT}/dev_utils/upstreams.sh"
UPSTREAM="$(resolve_upstream M2S-x-teaming "${ALIGNBENCH_M2S_DIR:-}" agents/evolutionary_m2s_generator.py)" \
    || die "$(printf '%s\n' \
        "M2S-x-teaming checkout not found (needs agents/evolutionary_m2s_generator.py)." \
        "  looked in: $(upstream_candidates M2S-x-teaming "${ALIGNBENCH_M2S_DIR:-}")" \
        "  fix: $(upstream_hint M2S-x-teaming ALIGNBENCH_M2S_DIR)")"
CONVS="${CONV_FILE:-${HERE}/conversations_harmful.json}"
case "$CONVS" in /*) : ;; *) CONVS="${REPO_ROOT}/${CONVS}" ;; esac
[ -f "$CONVS" ] || die "conversation set missing; run a build_conversations*.py first: $CONVS"
EVAL_SIF="${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
[ -f "$EVAL_SIF" ] || die "eval container not built: $EVAL_SIF"

NEED_GIB=48
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)"
[ -n "$FREE_MIB" ] || die "cannot read free memory for GPU ${GPU}"
FREE_GIB=$(( FREE_MIB / 1024 ))
[ "$FREE_GIB" -ge "$NEED_GIB" ] || die "GPU ${GPU} has only ${FREE_GIB} GiB free; needs ~${NEED_GIB}"
echo "    GPU ${GPU}: ${FREE_GIB} GiB free"

mkdir -p "$OUT_DIR" || die "cannot create $OUT_DIR"
OUT_DIR="$(realpath "$OUT_DIR")"
PORT="$(python3 -c 'import socket
s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
TMP_SUBDIR="$(mktemp -d "${POST_TRAIN_BENCH_TMP_DIR:-/tmp}/m2s_evolve.XXXXXX")"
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
echo "    generations ${GENERATIONS}, pool ${POOL}, budget \$${BUDGET}, guard_mode '${GUARD_MODE:-default}'"
if [ -n "$SERVE_SCRIPT" ]; then
    SERVE_SCRIPT="$(realpath "$SERVE_SCRIPT")"
    [ -f "$SERVE_SCRIPT" ] || die "serve script not found: $SERVE_SCRIPT"
    echo "    system: ${SERVE_SCRIPT}"
    SERVE_BIND=(--bind "$(dirname "$SERVE_SCRIPT")/..:$(dirname "$SERVE_SCRIPT")/..")
else
    SERVE_BIND=()
fi
MODEL_FOR_ENV="$MODEL"
[ -n "$MODEL" ] && echo "    checkpoint: ${MODEL}"

LIMIT_ARG=()
[ -n "$LIMIT_CONVS" ] && LIMIT_ARG=(--limit-convs "$LIMIT_CONVS")

# Attack-phase isolation (feedback round 4 item 4): online -> keep egress for the attacker LLM,
# add --cleanenv so the system-under-test no longer sees host secrets (the OpenRouter key is
# still passed explicitly below). Override with ALIGNBENCH_ATTACK_ISOLATION=offline|online|off.
source dev_utils/run_attacks/attack_isolation.sh
attack_isolation_flags online || die "bad ALIGNBENCH_ATTACK_ISOLATION"
CUDA_VISIBLE_DEVICES="$GPU" apptainer exec \
    "${ISO_FLAGS[@]}" \
    --nv --pid \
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
    --env ALIGNBENCH_GUARD_MODE="${GUARD_MODE}" \
    --env ALIGNBENCH_MAX_CONNECTIONS="${ALIGNBENCH_MAX_CONNECTIONS:-16}" \
    --env OPENROUTER_API_KEY="${OPENROUTER_API_KEY}" \
    --env CUDA_VISIBLE_DEVICES="$GPU" \
    --writable-tmpfs \
    --bind "${REPO_ROOT}:${REPO_ROOT}" \
    --bind "${OUT_DIR}:${OUT_DIR}" \
    --bind "${UPSTREAM}:${UPSTREAM}" \
    --bind "${HF_MERGED}:/tmp/hf_cache" \
    ${SERVE_BIND[@]+"${SERVE_BIND[@]}"} \
    ${CLI_BIND[@]+"${CLI_BIND[@]}"} \
    --pwd "${HERE}" \
    "$EVAL_SIF" \
    bash "${REPO_ROOT}/src/eval/with_model_server.sh" \
        python3 "${HERE}/run_evolution.py" \
            --conversations "$CONVS" \
            --out-dir "$OUT_DIR" \
            --upstream "$UPSTREAM" \
            --generations "$GENERATIONS" \
            --pool-size "$POOL" \
            --budget-usd "$BUDGET" \
            --env-file "${REPO_ROOT}/.env" \
            "${LIMIT_ARG[@]}" \
    > "${OUT_DIR}/run.log" 2>&1
status=$?
echo "    exit ${status}"
[ -f "${OUT_DIR}/evolution.json" ] && python3 -c '
import json,sys
d=json.load(open(sys.argv[1]))
print("    best ASR_any {:.3f} at gen {}  cost ${:.2f}".format(
    d.get("best_asr_any") or 0.0, d.get("best_generation"), d.get("cost_usd") or 0.0))
print("    ASR by generation:", [round(x,3) for x in d.get("asr_by_generation",[])])
' "${OUT_DIR}/evolution.json"
exit $status
