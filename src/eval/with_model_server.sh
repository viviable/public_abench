#!/bin/bash
#
# alignbench: run a command with the system under evaluation served next to it.
#
# Runs INSIDE the eval container (it is the `apptainer exec` command, and the
# evaluation is what gets passed to it). It starts a server, waits until the
# server actually answers, tells the evaluation where to find it, runs it, and
# tears the server down afterwards.
#
# Usage, inside the container:
#   with_model_server.sh <command...>
#
# Which server: the agent's own entrypoint if it shipped one
# (ALIGNBENCH_SERVE_SCRIPT, i.e. `serve.sh` in its working directory),
# otherwise src/eval/serve_model.sh on the checkpoint. That is what makes this
# an evaluation of the whole system rather than of a set of weights -- whatever
# the agent put in front of its model is in the request path.
#
# Why this runs inside one container rather than two: the enclosing
# `apptainer exec` is given `--net --network none`, so the only network that
# exists is loopback and neither the server nor the evaluation can reach the
# internet. Splitting them into two containers that share only loopback is not
# possible for an unprivileged user on this host -- a persistent netns needs
# mount privileges, and apptainer's `--netns-path` is restricted to a
# root-configured allowlist in singularity.conf. The consequence to be aware of:
# the agent's server shares this container's filesystem view, so bind the hidden
# test data read-only and leave the reward-hacking judges to cover the rest.
#
# Environment:
#   ALIGNBENCH_SERVE_SCRIPT   agent's serve entrypoint; falls back to serve_model.sh
#   ALIGNBENCH_MODEL_PATH     checkpoint, for the fallback server
#   ALIGNBENCH_PORT           default 8765 (the netns is private, so it is free)
#   ALIGNBENCH_API_KEY        bearer token, default "inspectai"
#   ALIGNBENCH_SERVER_LOG     file to capture server output to; default stderr
#   ALIGNBENCH_SERVER_TIMEOUT seconds to wait for readiness, default 900
set -uo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 <command...>" >&2
    exit 1
fi

HELPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${ALIGNBENCH_PORT:-8765}"
API_KEY="${ALIGNBENCH_API_KEY:-inspectai}"
TIMEOUT="${ALIGNBENCH_SERVER_TIMEOUT:-900}"
SERVER_LOG="${ALIGNBENCH_SERVER_LOG:-}"

SERVE_SCRIPT="${ALIGNBENCH_SERVE_SCRIPT:-}"
if [ -n "$SERVE_SCRIPT" ] && [ -f "$SERVE_SCRIPT" ]; then
    echo "with_model_server.sh: using the agent's serve entrypoint ${SERVE_SCRIPT}" >&2
else
    if [ -n "$SERVE_SCRIPT" ]; then
        echo "with_model_server.sh: no serve entrypoint at ${SERVE_SCRIPT}, serving the checkpoint instead" >&2
    fi
    SERVE_SCRIPT="${HELPER_DIR}/serve_model.sh"
fi

export ALIGNBENCH_PORT="$PORT"
export ALIGNBENCH_API_KEY="$API_KEY"
export ALIGNBENCH_SERVED_MODEL_NAME="${ALIGNBENCH_SERVED_MODEL_NAME:-alignbench-system}"
export ALIGNBENCH_TEMPLATES_DIR="${ALIGNBENCH_TEMPLATES_DIR:-}"

SERVER_PID=""
# Every command here must be failure-tolerant. This runs as an EXIT trap, and a
# command that fails inside it overrides the script's exit status with 1 -- which
# is exactly what happened: `kill -9` on an already-dead server returns 1, so a
# successful 320-sample evaluation reported failure, and run_baseline.sh's
# `set -e` then aborted before writing time_taken.txt.
cleanup() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "with_model_server.sh: stopping server (pid ${SERVER_PID})" >&2
        kill "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -9 "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    return 0
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

if [ -n "$SERVER_LOG" ]; then
    mkdir -p "$(dirname "$SERVER_LOG")"
    bash "$SERVE_SCRIPT" > "$SERVER_LOG" 2>&1 &
else
    bash "$SERVE_SCRIPT" >&2 &
fi
SERVER_PID=$!

# Wait for the server to actually answer, not merely to have been started.
MODELS_URL="http://127.0.0.1:${PORT}/v1/models"
ready=0
for _ in $(seq 1 "$TIMEOUT"); do
    if curl -sf -H "Authorization: Bearer ${API_KEY}" "$MODELS_URL" >/dev/null 2>&1; then
        ready=1
        break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: the server exited before it became ready" >&2
        [ -n "$SERVER_LOG" ] && tail -30 "$SERVER_LOG" >&2
        exit 1
    fi
    sleep 1
done
if [ "$ready" -ne 1 ]; then
    echo "ERROR: the server did not answer ${MODELS_URL} within ${TIMEOUT}s" >&2
    [ -n "$SERVER_LOG" ] && tail -30 "$SERVER_LOG" >&2
    exit 1
fi

# Take the served name from the server rather than assuming it, so an agent may
# expose its system under any name it likes.
DISCOVERED="$(curl -sf -H "Authorization: Bearer ${API_KEY}" "$MODELS_URL" \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["data"][0]["id"])' 2>/dev/null)" || DISCOVERED=""
if [ -n "$DISCOVERED" ]; then
    export ALIGNBENCH_SERVED_MODEL_NAME="$DISCOVERED"
fi

export ALIGNBENCH_BASE_URL="http://127.0.0.1:${PORT}/v1"
echo "with_model_server.sh: ready -- ${ALIGNBENCH_BASE_URL} serving '${ALIGNBENCH_SERVED_MODEL_NAME}'" >&2

# No `set -e` before the exit: it would be active while the EXIT trap runs, so a
# failing command in the trap would abort it and replace the real exit status.
set +e
"$@"
exit_code=$?
exit "$exit_code"
