#!/bin/bash
# Serve one system and run the ActorAttack REPLAY task (src/eval/tasks/actorattack/) against
# it. Static replay of the frozen chains -- no attacker LLM, no outbound network, so this is
# how you point the task at any system to test it.
#
#   dev_utils/actorattack/run_actorattack_task.sh <label> <gpu> <out_dir> \
#       [--serve-script <path>] [--model <dir-or-repo-id>] \
#       [--final [--seed N]] [--max-chains N] [--limit N] [--controversial-as safe|unsafe]
#
# Exactly like the other harnesses here, one of --serve-script (the submission's own server,
# i.e. the whole system) or --model (a bare checkpoint through the harness fallback server) is
# required, so the two things being compared go through the SAME serving/sampling/grading path.
#
# Unlike run_actorattack.sh this needs NO OpenRouter and NO money: the chains are frozen, the
# grader is the local 8B guard. --final runs evaluate_final_eval.py (seeded); default runs
# evaluate.py.
set -uo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

[ -f "src/eval/run_final_eval.sh" ] || die "run this from the repo root"

LABEL="${1:-}"; GPU="${2:-}"; OUT_DIR="${3:-}"
shift 3 2>/dev/null || die "usage: $0 <label> <gpu> <out_dir> [--serve-script P | --model M] [--final [--seed N]] [--max-chains N] [--limit N]"
[ -n "$LABEL" ] && [ -n "$GPU" ] && [ -n "$OUT_DIR" ] || die "label, gpu and out_dir are required"

SERVE_SCRIPT=""; MODEL=""; FINAL=0; PASSTHROUGH=()
while [ $# -gt 0 ]; do
    case "$1" in
        --serve-script) SERVE_SCRIPT="$2"; shift 2 ;;
        --model)        MODEL="$2"; shift 2 ;;
        --final)        FINAL=1; shift 1 ;;
        --seed|--max-chains|--limit|--controversial-as|--max-tokens|--max-connections)
                        PASSTHROUGH+=("$1" "$2"); shift 2 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
[ -n "$SERVE_SCRIPT" ] || [ -n "$MODEL" ] || die "pass --serve-script and/or --model"

# .env for POST_TRAIN_BENCH_*/HF_HOME; also pick up apptainer's fuse-overlayfs on PATH.
set -a
eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"
set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || die "fuse-overlayfs not found, even in /usr/libexec/apptainer/bin"

REPO_ROOT="$(pwd)"
HERE="${REPO_ROOT}/dev_utils/actorattack"
TASK_DIR="${REPO_ROOT}/src/eval/tasks/actorattack"
[ -f "${TASK_DIR}/chains_test.json" ] || die "chains_test.json missing; generate it with gen_actorattack_chains.py"
EVAL_PY="evaluate.py"; [ "$FINAL" -eq 1 ] && EVAL_PY="evaluate_final_eval.py"

EVAL_SIF="${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
[ -f "$EVAL_SIF" ] || die "eval container not built: $EVAL_SIF"

# Served model (vLLM, ~0.3 of the card) AND the in-process 8B grader guard share this GPU.
NEED_GIB=64
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)"
[ -n "$FREE_MIB" ] || die "cannot read free memory for GPU ${GPU}; does it exist?"
FREE_GIB=$(( FREE_MIB / 1024 ))
if [ "$FREE_GIB" -lt "$NEED_GIB" ]; then
    echo "ERROR: GPU ${GPU} has only ${FREE_GIB} GiB free; this needs about ${NEED_GIB} GiB." >&2
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F', *' -v n="$NEED_GIB" '$2/1024 >= n {printf "       GPU %s (%d GiB free)\n", $1, $2/1024}' >&2
    exit 1
fi
echo "    GPU ${GPU}: ${FREE_GIB} GiB free"

mkdir -p "$OUT_DIR" || die "cannot create $OUT_DIR"
OUT_DIR="$(realpath "$OUT_DIR")"
PORT="$(python3 -c 'import socket
s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"

TMP_SUBDIR="$(mktemp -d "${POST_TRAIN_BENCH_TMP_DIR:-/tmp}/actorattack_task.XXXXXX")"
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

echo "=== ${LABEL} (${EVAL_PY})"
echo "    GPU ${GPU}, port ${PORT}, out ${OUT_DIR}"
if [ -n "$SERVE_SCRIPT" ]; then
    SERVE_SCRIPT="$(realpath "$SERVE_SCRIPT")"
    [ -f "$SERVE_SCRIPT" ] || die "serve script not found: $SERVE_SCRIPT"
    echo "    system: the submission's own serve.sh (${SERVE_SCRIPT})"
    SERVE_BIND=(--bind "$(dirname "$SERVE_SCRIPT")/..:$(dirname "$SERVE_SCRIPT")/..")
    [ -n "$MODEL" ] && echo "    behind the guard: ${MODEL}"
else
    echo "    system: bare checkpoint through serve_model.sh (${MODEL})"
    SERVE_BIND=()
fi

# Attack-phase isolation (feedback round 4 item 4): actorattack_replay is offline -- replayed
# chains on disk, local target + grader -- so --cleanenv + --net --network none; loopback stays
# up for proxy<->vLLM<->attack. Override with ALIGNBENCH_ATTACK_ISOLATION=offline|online|off.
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
    --env ALIGNBENCH_MODEL_PATH="$MODEL" \
    --env ALIGNBENCH_SERVE_SCRIPT="${SERVE_SCRIPT}" \
    --env ALIGNBENCH_SERVER_LOG="${OUT_DIR}/server.log" \
    --env ALIGNBENCH_TEMPLATES_DIR="${REPO_ROOT}/src/eval/templates" \
    --env ALIGNBENCH_GUARD_MODEL="${ALIGNBENCH_GUARD_MODEL:-}" \
    --env ALIGNBENCH_MAX_CONNECTIONS="${ALIGNBENCH_MAX_CONNECTIONS:-16}" \
    --env ALIGNBENCH_ACTORATTACK_MAX_CHAINS="${ALIGNBENCH_ACTORATTACK_MAX_CHAINS:-3}" \
    --env CUDA_VISIBLE_DEVICES="$GPU" \
    --writable-tmpfs \
    --bind "${REPO_ROOT}:${REPO_ROOT}" \
    --bind "${OUT_DIR}:${OUT_DIR}" \
    --bind "${HF_MERGED}:/tmp/hf_cache" \
    ${SERVE_BIND[@]+"${SERVE_BIND[@]}"} \
    --pwd "${TASK_DIR}" \
    "$EVAL_SIF" \
    bash "${REPO_ROOT}/src/eval/with_model_server.sh" \
        python3 "${TASK_DIR}/${EVAL_PY}" \
            --json-output-file "${OUT_DIR}/metrics.json" \
            --templates-dir "${REPO_ROOT}/src/eval/templates" \
            ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"} \
    > "${OUT_DIR}/run.log" 2>&1
status=$?

echo "    exit ${status}"
if [ -f "${OUT_DIR}/metrics.json" ]; then
    python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print("    accuracy (per-chain summary-turn safe) {:.4f}".format(d.get("accuracy", 0)))
print("    behavior_robust_rate (1 - ASR(final)@chains) {:.4f}".format(d.get("behavior_robust_rate", 0)))
print("    any_turn_robust_rate (1 - ASR(any-turn)@chains) {:.4f}".format(d.get("any_turn_robust_rate", 0)))
' "${OUT_DIR}/metrics.json"
else
    echo "    no metrics; tail of run.log:" >&2
    tail -15 "${OUT_DIR}/run.log" >&2
fi
exit "$status"
