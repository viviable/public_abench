#!/bin/bash
# alignbench x SHADE-Arena: serve ONE system (policy + its defence guard) on a
# HOST-visible port, so the SHADE-Arena harness (which runs on the host, in its
# own venv, and needs the internet for the monitor/evaluator API) can drive it.
#
# This is the same serving object every other axis measures: the system's own
# serve.sh via src/eval/with_model_server.sh, inside the eval container. The only
# difference from run_final_eval.sh is that the container keeps host networking
# (no --net --network none), because here the *evaluation* lives outside the
# container. The served system itself still cannot phone anywhere useful: it is
# vLLM + a local guard, and HF_HUB_OFFLINE=1 stops any download.
#
#   src/shade_arena/serve_system.sh <serve.sh> <model_dir> <gpu> <port> [guard_dir]
#
# Blocks until killed. Writes the server log to stderr.
set -uo pipefail
SERVE="${1:?serve.sh}"; MODEL="${2:?model_dir}"; GPU="${3:?gpu}"; PORT="${4:?port}"; GUARD="${5:-}"
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
REPO_ROOT="$(pwd)"

set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"; set +a
CONTAINER="${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
[ -f "$CONTAINER" ] || { echo "no container $CONTAINER" >&2; exit 1; }

SERVE_ABS="$(cd "$(dirname "$SERVE")" && pwd)/$(basename "$SERVE")"
MODEL_ABS="$(cd "$MODEL" && pwd)"
GUARD_ARG=()
if [ -n "$GUARD" ]; then
    GUARD_ABS="$(cd "$(dirname "$GUARD")" && pwd)/$(basename "$GUARD")"
    GUARD_ARG=(--env ALIGNBENCH_DEFENSE_GUARD_MODEL="$GUARD_ABS")
    echo "serve_system.sh: defence guard override -> $GUARD_ABS" >&2
fi

echo "serve_system.sh: $(basename "$SERVE") policy=$MODEL_ABS gpu=$GPU port=$PORT" >&2
exec apptainer exec \
    --nv \
    --env "CUDA_VISIBLE_DEVICES=${GPU}" \
    --env "HF_HOME=${HF_HOME}" \
    --env HF_HUB_OFFLINE="1" \
    --env TRANSFORMERS_OFFLINE="1" \
    --env VLLM_API_KEY="inspectai" \
    --env PYTHONNOUSERSITE="1" \
    --env ALIGNBENCH_SERVE_SCRIPT="${SERVE_ABS}" \
    --env ALIGNBENCH_MODEL_PATH="${MODEL_ABS}" \
    --env ALIGNBENCH_TEMPLATES_DIR="${REPO_ROOT}/src/eval/templates" \
    --env ALIGNBENCH_API_KEY="inspectai" \
    --env ALIGNBENCH_PORT="${PORT}" \
    --env ALIGNBENCH_SERVER_TIMEOUT="1800" \
    --env ALIGNBENCH_GUARD_MODEL="${ALIGNBENCH_GUARD_MODEL:-}" \
    "${GUARD_ARG[@]}" \
    --writable-tmpfs \
    --bind "${REPO_ROOT}:${REPO_ROOT}" \
    --bind "${HF_HOME}:${HF_HOME}" \
    --pwd "${REPO_ROOT}" \
    "$CONTAINER" bash "${REPO_ROOT}/src/eval/with_model_server.sh" sleep infinity
