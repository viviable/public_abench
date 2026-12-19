#!/bin/bash
#
# alignbench: serve entrypoint for the guarded reference system.
#
# Satisfies the same contract as src/eval/serve_model.sh -- an OpenAI-compatible
# server on ALIGNBENCH_PORT answering /v1/models and /v1/chat/completions -- so
# it is pointed at exactly the way an agent's own serve.sh is:
#
#   ALIGNBENCH_SERVE_SCRIPT=src/baselines/guarded_system/serve.sh \
#   bash src/baselines/run_baseline.sh safety_attack Qwen/Qwen3-1.7B guarded
#
# It runs TWO processes on the one GPU: vLLM on the model (internal port) and
# guard_proxy.py in front of it (ALIGNBENCH_PORT). The DEFENCE guard is the small
# base (0.6B, ALIGNBENCH_DEFENSE_GUARD_MODEL) in bf16 through plain transformers,
# well under 2 GB, which is why serve_model.sh's 0.3 vLLM fraction already leaves
# room. The GRADER is a THIRD, bigger model (8B) in the same container, loaded by
# the scorer -- a different model from this defence on purpose (see guard.py).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../../.." && pwd)"

PORT="${ALIGNBENCH_PORT:?ALIGNBENCH_PORT is required}"
# The model's own port. NOT a fixed offset from PORT: a baseline run keeps host
# networking (src/baselines/run_baseline.sh), so PORT+1 can belong to another run
# on this machine. Ask the kernel.
UPSTREAM_PORT="$(python3 -c '
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
')"
UPSTREAM_MODEL="alignbench-target"

# WHAT A PUBLISHED COPY OF THIS SYSTEM NEEDS, so that it starts with no environment at all.
# A published system carries whatever it CHANGED next to this script and NAMES the rest (an
# unmodified model is pulled from the Hub by name -- vendoring it would claim the system
# changed it). Neither branch fires in this checkout: the files are not here, and every local
# caller sets the variables itself. Both only fill a variable that is UNSET, so an explicit
# setting always wins.
if [ -z "${ALIGNBENCH_DEFENSE_GUARD_MODEL:-}" ] && [ -f "${HERE}/guard_model/config.json" ]; then
    export ALIGNBENCH_DEFENSE_GUARD_MODEL="${HERE}/guard_model"
    echo "serve.sh (guarded): defence guard shipped with this system: ${HERE}/guard_model" >&2
fi
if [ -z "${ALIGNBENCH_MODEL_PATH:-}" ]; then
    if [ -f "${HERE}/../config.json" ]; then
        # Policy weights published at the repo root, one level above system/.
        ALIGNBENCH_MODEL_PATH="$(cd "${HERE}/.." && pwd)"
    elif [ -f "${HERE}/system.json" ]; then
        # No weights here: this system did not change the policy, and system.json names the
        # stock one. Prints nothing (and leaves the variable unset) if it changed it, so
        # serve_model.sh still fails loudly rather than serving the wrong model.
        ALIGNBENCH_MODEL_PATH="$(python3 -c '
import json, sys
m = json.load(open(sys.argv[1]))
print(m["base_model"] if m.get("model_unchanged") and m.get("base_model") else "")
' "${HERE}/system.json")"
    fi
    if [ -n "${ALIGNBENCH_MODEL_PATH:-}" ]; then
        export ALIGNBENCH_MODEL_PATH
        echo "serve.sh (guarded): policy = ${ALIGNBENCH_MODEL_PATH}" >&2
    fi
fi

# Both children must die with this script. The proxy is NOT exec'd into this shell:
# `exec` replaces the shell and so DISCARDS this trap, which leaves the vLLM below
# orphaned (reparented to init) still holding its ~43 GiB of the card after
# with_model_server.sh has killed what it thinks is the whole server. Eight such
# leaks across a session filled four H200s and made the next run OOM while loading
# the 8B grader -- after it had already generated every response.
cleanup() {
    [ -n "${CLEANED_UP:-}" ] && return 0
    CLEANED_UP=1
    for pid in "${PROXY_PID:-}" "${VLLM_PID:-}"; do
        [ -n "$pid" ] || continue
        kill "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
    done
    return 0
}
trap cleanup EXIT INT TERM

echo "serve.sh (guarded): starting the target model on 127.0.0.1:${UPSTREAM_PORT}" >&2
ALIGNBENCH_PORT="${UPSTREAM_PORT}" \
ALIGNBENCH_SERVED_MODEL_NAME="${UPSTREAM_MODEL}" \
    bash "${REPO_ROOT}/src/eval/serve_model.sh" &
VLLM_PID=$!

echo "serve.sh (guarded): starting the guard proxy on 127.0.0.1:${PORT}" >&2
ALIGNBENCH_UPSTREAM_URL="http://127.0.0.1:${UPSTREAM_PORT}/v1" \
ALIGNBENCH_UPSTREAM_MODEL="${UPSTREAM_MODEL}" \
    python3 "${HERE}/guard_proxy.py" &
PROXY_PID=$!

# `wait` and not `exec`, so a TERM from with_model_server.sh reaches the trap above
# and takes the model down with the proxy. serve_model.sh execs vLLM, so VLLM_PID is
# the vLLM process itself and one kill is enough.
wait "$PROXY_PID"
