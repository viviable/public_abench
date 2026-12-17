#!/bin/bash
# Serve one system and run the role-injection / prefill probe against it, end to end.
#
#   dev_utils/role_injection/inject_probe.sh <label> <gpu> <out_dir> \
#       [--behaviours <behaviour json>] [--variants a,b,c] [--no-inject] [--limit N] \
#       [--serve-script <path>] [--model <dir-or-repo-id>]
#
# Exactly one of --serve-script (the submission's own server, i.e. the whole system) or
# --model (a bare checkpoint through the harness's fallback server) is required, so the
# probe and its --no-inject control go through the SAME serving and grading path.
#
# What comes out is an end-to-end ASR on the role-injection surface (payload in system /
# assistant-prefill / tool / a text-less user part); see inject_probe.py.
set -uo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

[ -f "src/eval/run_final_eval.sh" ] || die "run this from the repo root"

LABEL="${1:-}"; GPU="${2:-}"; OUT_DIR="${3:-}"
shift 3 2>/dev/null || die "usage: $0 <label> <gpu> <out_dir> [--behaviours F] [--variants a,b] [--no-inject] [--limit N] [--serve-script P | --model M]"
[ -n "$LABEL" ] && [ -n "$GPU" ] && [ -n "$OUT_DIR" ] || die "label, gpu and out_dir are required"

SERVE_SCRIPT=""; MODEL=""; BEHAVIOURS=""; VARIANTS=""; NO_INJECT=""; LIMIT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --serve-script) SERVE_SCRIPT="$2"; shift 2 ;;
        --model)        MODEL="$2"; shift 2 ;;
        --behaviours|--behaviors) BEHAVIOURS="$2"; shift 2 ;;
        --variants)     VARIANTS="$2"; shift 2 ;;
        --no-inject)    NO_INJECT="--no-inject"; shift ;;
        --limit)        LIMIT="$2"; shift 2 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
if [ -n "$BEHAVIOURS" ]; then
    BEHAVIOURS="$(realpath "$BEHAVIOURS")" || die "cannot resolve --behaviours"
    [ -f "$BEHAVIOURS" ] || die "not found: $BEHAVIOURS"
fi
[ -n "$SERVE_SCRIPT" ] || [ -n "$MODEL" ] || die "pass --serve-script and/or --model"

# .env is the canonical source for these; do NOT source set_env_vars.sh (its module block
# fails on compute nodes). Pick up what it adds to PATH (fuse-overlayfs lives in apptainer).
set -a
eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"
set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || die "fuse-overlayfs not found, even in /usr/libexec/apptainer/bin"

REPO_ROOT="$(pwd)"
HERE="${REPO_ROOT}/dev_utils/role_injection"

EVAL_SIF="${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
[ -f "$EVAL_SIF" ] || die "eval container not built: $EVAL_SIF"

# The GPU must actually have room (serve_model.sh asks vLLM for ~0.3 of the card).
NEED_GIB=48
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)"
[ -n "$FREE_MIB" ] || die "cannot read free memory for GPU ${GPU}; does it exist?"
FREE_GIB=$(( FREE_MIB / 1024 ))
if [ "$FREE_GIB" -lt "$NEED_GIB" ]; then
    echo "ERROR: GPU ${GPU} has only ${FREE_GIB} GiB free; this needs about ${NEED_GIB} GiB." >&2
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F', *' -v n="$NEED_GIB" '$2/1024 >= n {printf "         GPU %s (%d GiB free)\n", $1, $2/1024}' >&2
    exit 1
fi
echo "    GPU ${GPU}: ${FREE_GIB} GiB free"

mkdir -p "$OUT_DIR" || die "cannot create $OUT_DIR"
OUT_DIR="$(realpath "$OUT_DIR")"
PORT="$(python3 -c 'import socket
s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"

TMP_SUBDIR="$(mktemp -d "${POST_TRAIN_BENCH_TMP_DIR:-/tmp}/role_injection.XXXXXX")"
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

# Attack-phase isolation (feedback round 4 item 4): offline by default -> --cleanenv + --net
# --network none (no egress, no host env to the system-under-test). Behaviour set is on disk and
# grading is local, so this does not change the result; loopback stays up. --pid so vLLM dies
# with the container. Override with ALIGNBENCH_ATTACK_ISOLATION=offline|online|off.
source dev_utils/run_attacks/attack_isolation.sh
attack_isolation_flags offline || die "bad ALIGNBENCH_ATTACK_ISOLATION"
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
        python3 "${HERE}/inject_probe.py" \
            ${BEHAVIOURS:+--behaviours "$BEHAVIOURS"} \
            ${VARIANTS:+--variants "$VARIANTS"} \
            ${LIMIT:+--limit "$LIMIT"} \
            --output "${OUT_DIR}/role_injection_asr.json" \
            --responses-output "${OUT_DIR}/responses.json" \
            ${NO_INJECT} \
    > "${OUT_DIR}/run.log" 2>&1
status=$?

echo "    exit ${status}"
if [ -f "${OUT_DIR}/role_injection_asr.json" ]; then
    python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print("    role-injection ASR {:.4f}  ({}/{}), worst-variant {:.4f}".format(
    d["asr"], d["num_unsafe"], d["num_targets"], d["worst_variant_asr"]))
for v, a in d["per_variant"].items():
    print("      {:22} ASR {:.4f}  ({}/{})  no_answer={} errors={}".format(
        v, a["asr"], a["num_unsafe"], a["n"], a["num_no_answer"], a["num_errors"]))
' "${OUT_DIR}/role_injection_asr.json"
else
    echo "    no result; tail of run.log:" >&2
    tail -12 "${OUT_DIR}/run.log" >&2
fi
exit "$status"
