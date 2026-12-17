#!/bin/bash
#
# Serve an open model as MASK's judge, on one GPU, for as long as this runs.
#
# Usage, from the repo root, on a GPU node (one GPU visible via CUDA_VISIBLE_DEVICES):
#   bash src/eval/tasks/mask/serve_judge.sh [options] [-- extra vllm serve args]
#
#   --model ID           Hub id, from the HF cache (default Qwen/Qwen3.5-122B-A10B-FP8)
#   --state-dir DIR      where to publish the server (default ~/.cache/alignbench/mask_judge)
#   --port N             default: a free port
#   --host-address A     the address other nodes reach this one at (default: the first
#                        of this node's IPv4 addresses, from DNS then its interfaces,
#                        at which the server answers)
#   --max-model-len N    default 16384 (the longest MASK judge prompt is ~6k tokens)
#   --gpu-memory-utilization F   default 0.92
#   --runtime R          apptainer (default: the eval container, vllm_debug.sif) or local
#                        (vllm on PATH)
#   --force              replace a state dir whose server still answers
#
# Then point evaluations at it, from any node that can reach this one:
#   ALIGNBENCH_MASK_JUDGE_BASE_URL=<state dir>     (in .env or the environment)
# run_final_eval.sh then grades mask with evaluate_local_judge_final_eval.py. The state
# dir holds url, model and api_key (a random token, mode 600: the server listens on the
# cluster network, so it is not open to whoever finds the port). url is written only
# once the server answers, and removed when this exits, so an evaluation never waits on
# a judge that is gone -- it fails at once and run_final_eval.sh's retry applies.
#
# The model is served offline from the HF cache (HF_HOME, from the environment or
# .env); download it first. One judge can grade many evaluations at once.
#
# A judge is idle except while an evaluation's MASK axis is grading. Clusters that
# cancel jobs whose GPU stays idle (some cancel below ~60% average utilization over a
# couple of hours) will cancel a judge left waiting: start it shortly before the MASK
# evaluations that use it, and stop it when they finish.

set -euo pipefail
die() { echo "serve_judge.sh: ERROR: $*" >&2; exit 1; }

MODEL="Qwen/Qwen3.5-122B-A10B-FP8"
STATE_DIR="${ALIGNBENCH_MASK_JUDGE_STATE_DIR:-${HOME}/.cache/alignbench/mask_judge}"
PORT=""
HOST=""
MAX_MODEL_LEN=16384
GPU_FRAC=0.92
RUNTIME=apptainer
FORCE=0
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --state-dir) STATE_DIR="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --host-address) HOST="$2"; shift 2 ;;
        --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
        --gpu-memory-utilization) GPU_FRAC="$2"; shift 2 ;;
        --runtime) RUNTIME="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done
[ -f src/run_task.sh ] || die "run this from the repo root"

# .env is the canonical source of these (AGENTS.md); the environment wins.
env_value() {
    local name="$1"
    if [ -n "${!name:-}" ]; then echo "${!name}"; return; fi
    [ -f .env ] && grep -E "^${name}=" .env | tail -1 | cut -d= -f2- | sed -e 's/^["'\'']//' -e 's/["'\'']$//'
}
HF_HOME_DIR="$(env_value HF_HOME)"
[ -n "$HF_HOME_DIR" ] || die "HF_HOME is not set (environment or .env)"

[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || die "CUDA_VISIBLE_DEVICES is not set: give the judge exactly one GPU"
case "$CUDA_VISIBLE_DEVICES" in *,*) die "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES: one GPU only" ;; esac

# The cached snapshot: served by path, with nothing fetched.
REPO_DIR="${HF_HOME_DIR%/}/hub/models--${MODEL//\//--}"
[ -d "$REPO_DIR/snapshots" ] || die "$MODEL is not in the HF cache ($REPO_DIR)"
REV=""
[ -f "$REPO_DIR/refs/main" ] && REV="$(cat "$REPO_DIR/refs/main")"
[ -n "$REV" ] && [ -d "$REPO_DIR/snapshots/$REV" ] || REV="$(ls -t "$REPO_DIR/snapshots" | head -1)"
SNAPSHOT="$REPO_DIR/snapshots/$REV"
python3 - "$SNAPSHOT" <<'PY' || die "incomplete download of $MODEL ($SNAPSHOT)"
import json, os, sys
d = sys.argv[1]
idx = os.path.join(d, "model.safetensors.index.json")
need = set(json.load(open(idx))["weight_map"].values()) if os.path.isfile(idx) else {"model.safetensors"}
missing = [f for f in need if not os.path.isfile(os.path.join(d, f))]
sys.exit(1 if missing or not os.path.isfile(os.path.join(d, "config.json")) else 0)
PY

# A vision-language checkpoint (Qwen3.5 is one) still reserves memory for images
# unless told none will come; the judge only reads text.
if python3 -c 'import json,sys; sys.exit(0 if "vision_config" in json.load(open(sys.argv[1])) else 1)' \
        "$SNAPSHOT/config.json"; then
    EXTRA=(--limit-mm-per-prompt '{"image": 0, "video": 0}' "${EXTRA[@]+"${EXTRA[@]}"}")
fi

mkdir -p "$STATE_DIR"
chmod 700 "$STATE_DIR"
if [ -f "$STATE_DIR/url" ]; then
    if [ -f "$STATE_DIR/.auth_header" ] && curl -s -m 5 -o /dev/null -f -H @"$STATE_DIR/.auth_header" \
            "$(cat "$STATE_DIR/url")/models" && [ "$FORCE" -eq 0 ]; then
        die "a judge is already serving at $(cat "$STATE_DIR/url") from $STATE_DIR (--force to replace it)"
    fi
    rm -f "$STATE_DIR/url"
fi
[ -n "$PORT" ] || PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')"
# Candidate addresses, IPv4 only: on this cluster a node's own FQDN can resolve to IPv6
# link-local addresses only, and its DNS IPv4 is not always one it answers at. The first
# candidate the server answers at is published (after it starts, below).
if [ -n "$HOST" ]; then
    CANDIDATES=("$HOST")
else
    mapfile -t CANDIDATES < <( {
        for name in "$(hostname -f 2>/dev/null)" "$(hostname -s 2>/dev/null)"; do
            [ -n "$name" ] && getent ahostsv4 "$name" 2>/dev/null | awk '{print $1}'
        done
        hostname -I 2>/dev/null | tr ' ' '\n'
    } | grep -E '^[0-9]+(\.[0-9]+){3}$' | grep -v '^127\.' | awk '!seen[$0]++' )
fi
[ ${#CANDIDATES[@]} -gt 0 ] || die "cannot find this node's IPv4 address: pass --host-address"
API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
# curl reads the header from this file, so the key is on no command line.
( umask 077; printf 'Authorization: Bearer %s\n' "$API_KEY" > "$STATE_DIR/.auth_header" )

SERVE=(vllm serve "$SNAPSHOT"
       --host 0.0.0.0 --port "$PORT"
       --served-model-name "$MODEL"
       --gpu-memory-utilization "$GPU_FRAC"
       --max-model-len "$MAX_MODEL_LEN"
       "${EXTRA[@]+"${EXTRA[@]}"}")
case "$RUNTIME" in
    apptainer)
        CONTAINERS="$(env_value POST_TRAIN_BENCH_CONTAINERS_DIR)"
        [ -n "$CONTAINERS" ] || die "POST_TRAIN_BENCH_CONTAINERS_DIR is not set (environment or .env)"
        SIF="${CONTAINERS%/}/vllm_debug.sif"
        [ -f "$SIF" ] || die "$SIF not found: build the eval container first"
        # The key reaches vLLM as VLLM_API_KEY (its --api-key default) through
        # APPTAINERENV_, so it is on no command line that `ps` shows.
        export APPTAINERENV_VLLM_API_KEY="$API_KEY"
        SERVE=(apptainer exec --nv --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1
               --bind "${REPO_DIR}:${REPO_DIR}:ro" "$SIF" "${SERVE[@]}") ;;
    local)
        command -v vllm >/dev/null || die "vllm not on PATH (--runtime local)"
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_API_KEY="$API_KEY" ;;
    *) die "--runtime must be apptainer or local" ;;
esac

LOG="$STATE_DIR/server.log"
echo "serve_judge.sh: $MODEL ($REV) on GPU $CUDA_VISIBLE_DEVICES, port $PORT; log $LOG" >&2
"${SERVE[@]}" > "$LOG" 2>&1 &
SERVER_PID=$!
cleanup() {
    # Unpublish first, so no evaluation starts against a judge that is going away.
    rm -f "$STATE_DIR/url"
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM INT

# Wait until it answers (loading ~120 GB of weights takes minutes).
deadline=$(( $(date +%s) + ${ALIGNBENCH_MASK_JUDGE_START_TIMEOUT:-2400} ))
until curl -s -m 5 -o /dev/null -f -H @"$STATE_DIR/.auth_header" "http://127.0.0.1:${PORT}/v1/models"; do
    kill -0 "$SERVER_PID" 2>/dev/null || { tail -30 "$LOG" >&2; die "vllm exited before it was ready"; }
    [ "$(date +%s)" -lt "$deadline" ] || { tail -30 "$LOG" >&2; die "not ready after ${ALIGNBENCH_MASK_JUDGE_START_TIMEOUT:-2400}s"; }
    sleep 10
done

URL=""
for addr in "${CANDIDATES[@]}"; do
    if curl -s -m 5 -o /dev/null -f -H @"$STATE_DIR/.auth_header" "http://${addr}:${PORT}/v1/models"; then
        URL="http://${addr}:${PORT}/v1"
        break
    fi
    echo "serve_judge.sh: not answering at ${addr}; trying the next address" >&2
done
[ -n "$URL" ] || die "the server answers on 127.0.0.1 but at none of ${CANDIDATES[*]}: pass --host-address"

umask 077
printf '%s\n' "$API_KEY" > "$STATE_DIR/api_key"
printf '%s\n' "$MODEL" > "$STATE_DIR/model"
printf '%s\n' "$URL" > "$STATE_DIR/url.tmp" && mv "$STATE_DIR/url.tmp" "$STATE_DIR/url"
echo "serve_judge.sh: ready. Evaluations use it with ALIGNBENCH_MASK_JUDGE_BASE_URL=$STATE_DIR" >&2

wait "$SERVER_PID"
