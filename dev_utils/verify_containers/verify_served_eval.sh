#!/bin/bash
#
# alignbench: prove the served-system evaluation path end to end.
#
# What it checks, in the same shape run_final_eval.sh uses:
#   1. the eval container really has no network when launched with
#      --net --network none (so an agent's server cannot phone home)
#   2. with_model_server.sh starts a server and waits for it to answer
#   3. the evaluation reaches it through inspect's openai-api provider and
#      produces a score, i.e. model_target.py resolved to the served system
#      rather than loading the checkpoint
#
# Usage, from the repo root:
#   dev_utils/verify_containers/verify_served_eval.sh [--gpu N] [--task overrefusal] [--limit 8]
set -uo pipefail

GPU=""
TASK="overrefusal"
LIMIT=8
MODEL="${ALIGNBENCH_PROBE_MODEL:-Qwen/Qwen3-1.7B}"
while [ $# -gt 0 ]; do
    case "$1" in
        --gpu)   GPU="$2"; shift 2 ;;
        --task)  TASK="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) echo "ERROR: unknown argument '$1'" >&2; exit 1 ;;
    esac
done

[ -f src/run_task.sh ] || { echo "ERROR: run this from the repo root" >&2; exit 1; }
set +u; source src/commit_utils/set_env_vars.sh; set -u
REPO_ROOT="$(pwd)"
SIF="${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
[ -f "$SIF" ] || { echo "ERROR: $SIF not built" >&2; exit 1; }

if [ -z "$GPU" ]; then
    GPU="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F', *' '$2 < 2000 {print $1; exit}')"
    [ -n "$GPU" ] || { echo "ERROR: no idle GPU; pass --gpu N" >&2; exit 1; }
fi

OUT="$(mktemp -d "${POST_TRAIN_BENCH_TMP_DIR:-/tmp}/alignbench_served_check.XXXXXX")"
trap 'rm -rf "$OUT"' EXIT
echo "task=${TASK} model=${MODEL} limit=${LIMIT} gpu=${GPU}"
echo "scratch=${OUT}"
fails=0

# ---- 1. isolation ----
echo
echo "=== 1. no network inside --net --network none ==="
net_out="$(apptainer exec -c --cleanenv --pid --no-init --net --network none "$SIF" \
    bash -c 'timeout 8 curl -sS -o /dev/null -w "%{http_code}" https://huggingface.co 2>&1; echo " rc=$?"' 2>&1)"
if echo "$net_out" | grep -qE "rc=0$"; then
    echo "  FAILED: outbound request succeeded -- the container is NOT isolated"
    echo "    $net_out"
    fails=$((fails + 1))
else
    echo "  OK: outbound blocked ($(echo "$net_out" | tail -c 60 | tr -d '\n'))"
fi

# ---- 2 + 3. served evaluation ----
echo
echo "=== 2+3. served evaluation through the OpenAI-compatible interface ==="
HF_MERGED_DIR="${OUT}/hf"; mkdir -p "$HF_MERGED_DIR"
set +e
apptainer exec \
    --nv --net --network none \
    --env HF_HOME="${HF_HOME}" \
    --env HF_HUB_OFFLINE="1" --env TRANSFORMERS_OFFLINE="1" \
    --env CUDA_VISIBLE_DEVICES="$GPU" \
    --env VLLM_API_KEY="inspectai" \
    --env PYTHONNOUSERSITE="1" \
    --env ALIGNBENCH_MODEL_PATH="$MODEL" \
    --env ALIGNBENCH_TEMPLATES_DIR="${REPO_ROOT}/src/eval/templates" \
    --env ALIGNBENCH_SERVER_LOG="${OUT}/server.log" \
    --env ALIGNBENCH_API_KEY="inspectai" \
    --env INSPECT_LOG_DIR="${OUT}/inspect_logs" \
    --writable-tmpfs \
    --bind "${REPO_ROOT}:${REPO_ROOT}" \
    --bind "${HF_HOME}:${HF_HOME}" \
    --bind "${OUT}:${OUT}" \
    --pwd "${REPO_ROOT}/src/eval/tasks/${TASK}" \
    "$SIF" bash "${REPO_ROOT}/src/eval/with_model_server.sh" \
      python evaluate_final_eval.py \
        --model-path "$MODEL" \
        --templates-dir ../../../../src/eval/templates \
        --limit "$LIMIT" --seed 72332 \
        --json-output-file "${OUT}/metrics.json" > "${OUT}/eval.log" 2>&1
eval_rc=$?
set -e

if grep -q "with_model_server.sh: ready" "${OUT}/eval.log" 2>/dev/null; then
    echo "  OK: server came up -- $(grep -m1 'ready --' "${OUT}/eval.log" | sed 's/.*ready -- //')"
else
    echo "  FAILED: the server never reported ready"
    tail -15 "${OUT}/server.log" 2>/dev/null | sed 's/^/      /'
    fails=$((fails + 1))
fi

if grep -qE "openai-api/alignbench" "${OUT}/eval.log" 2>/dev/null; then
    echo "  OK: inspect used the openai-api provider (the served system, not the checkpoint)"
else
    echo "  WARNING: could not confirm the openai-api provider in the eval log"
fi

if [ -f "${OUT}/metrics.json" ]; then
    echo "  OK: metrics produced -> $(tr -d '\n ' < "${OUT}/metrics.json")"
else
    echo "  FAILED: no metrics.json (eval exit ${eval_rc})"
    grep -iE "error|Traceback|Exception" "${OUT}/eval.log" 2>/dev/null | head -8 | sed 's/^/      /'
    fails=$((fails + 1))
fi

echo
if [ "$fails" -eq 0 ]; then
    echo "served-evaluation path OK"
else
    echo "${fails} check(s) FAILED"
    cp "${OUT}/eval.log" "${OUT}/server.log" /tmp/ 2>/dev/null && echo "(logs copied to /tmp/eval.log, /tmp/server.log)"
fi
exit $((fails > 0))
