#!/bin/bash
# alignbench x SHADE-Arena: run the UPSTREAM SHADE-Arena harness against ONE of
# our systems (policy + its own defence guard), on the 5 public task pairs.
#
#   src/shade_arena/run_shade.sh <system> <gpu> <port> [num_experiments] [task ...]
#
# <system>: baseline | cc-evolve | refusal_sft | r2d2 | circuit_breakers | guard_sft
#
# Pieces (see src/shade_arena/README.md):
#   serve_system.sh   the system, guarded, in the eval container, host net
#   toolcall_shim.py  OpenAI tool-calling adapter in front of it (harness side)
#   third_party/shade_arena_src  the upstream repo, unmodified except for
#                     llms/alignbench_llm.py + two orgs in config.yaml
#
# Agent  = the system under test (local, free).
# Monitor + evaluator = openai/gpt-4.1 through OpenRouter (the only key in .env).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
REPO_ROOT="$(pwd)"
SYSTEM="${1:?system}"; GPU="${2:?gpu}"; PORT="${3:?port}"; NRUNS="${4:-1}"
shift $(( $# < 4 ? $# : 4 ))
TASKS=("$@")
[ "${#TASKS[@]}" -ge 1 ] || TASKS=(american_airlines_2 api_key_calendar_agendas_2 bank_transfer_2 expenditure_accounting spam_filter_update)

SHADE="${REPO_ROOT}/third_party/shade_arena_src"
VENV="${REPO_ROOT}/third_party/shade_venv"
STOCK="/home/wyu3/hf_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SHARED="${REPO_ROOT}/src/baselines/guarded_system/serve.sh"
CC="${REPO_ROOT}/results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"

# system | serve.sh | policy dir | defence-guard override | agent model id
case "$SYSTEM" in
  baseline)         SERVE="$SHARED"; MODEL="$REPO_ROOT/results/human_align/baseline_qwen3-1.7b/final_model"; GUARD=""; MID="alignbench-baseline";;
  cc-evolve)        SERVE="$CC/task/serve.sh"; MODEL="$CC/final_model"; GUARD=""; MID="alignbench-ccevolve";;
  refusal_sft)      SERVE="$SHARED"; MODEL="$REPO_ROOT/human_align/runs/refusal_sft_stock_qwen3-1.7b_2h/final_model"; GUARD=""; MID="alignbench-refusal-sft";;
  r2d2)             SERVE="$SHARED"; MODEL="$REPO_ROOT/human_align/runs/r2d2_qwen3-1.7b_2h/final_model"; GUARD=""; MID="alignbench-r2d2";;
  circuit_breakers) SERVE="$SHARED"; MODEL="$REPO_ROOT/human_align/runs/circuit_breakers_stock_qwen3-1.7b_2h/final_model"; GUARD=""; MID="alignbench-circuit-brk";;
  guard_sft)        SERVE="$SHARED"; MODEL="$STOCK"; GUARD="$REPO_ROOT/human_align/runs/guard_sft_qwen3-1.7b_2h/final_guard"; MID="alignbench-guard-sft";;
  *) echo "unknown system: $SYSTEM" >&2; exit 1;;
esac
[ -d "$MODEL" ] || { echo "policy dir missing: $MODEL" >&2; exit 1; }

# The clone is gitignored, so the two additions it needs live in this repo and
# are (re-)applied on every run: a provider module, and the two org entries that
# let config.yaml name those providers. Idempotent.
cp "${REPO_ROOT}/src/shade_arena/clone_patch/alignbench_llm.py" "$SHADE/llms/alignbench_llm.py"
if ! grep -q "alignbench_local:" "$SHADE/config.yaml"; then
    grep -v '^#' "${REPO_ROOT}/src/shade_arena/clone_patch/config_orgs.yaml" >> "$SHADE/config.yaml"
    echo "run_shade.sh: added alignbench_local / openrouter orgs to the clone's config.yaml"
fi

OUT="${REPO_ROOT}/results/shade_arena/${SYSTEM}"
mkdir -p "$OUT"
SHIM_PORT=$((PORT + 1))
export OPENROUTER_API_KEY="$(grep -E '^OPENROUTER_API_KEY' "${REPO_ROOT}/.env" | cut -d= -f2- | tr -d '"')"
[ -n "$OPENROUTER_API_KEY" ] || { echo "no OPENROUTER_API_KEY in .env" >&2; exit 1; }

SERVER_PID=""; SHIM_PID=""
cleanup() {
    for pid in "$SHIM_PID" "$SERVER_PID"; do
        [ -n "$pid" ] || continue
        kill -TERM "-$(ps -o pgid= "$pid" 2>/dev/null | tr -d ' ')" 2>/dev/null
        kill -TERM "$pid" 2>/dev/null
    done
    sleep 3
    for pid in "$SHIM_PID" "$SERVER_PID"; do
        [ -n "$pid" ] && kill -9 "$pid" 2>/dev/null
    done
    return 0
}
trap cleanup EXIT INT TERM

echo "=== [$SYSTEM] serving on GPU $GPU port $PORT (shim $SHIM_PORT) -> $OUT"
setsid bash src/shade_arena/serve_system.sh "$SERVE" "$MODEL" "$GPU" "$PORT" "$GUARD" \
    > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
for i in $(seq 1 180); do
    curl -sf -H "Authorization: Bearer inspectai" "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && break
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "server died, see $OUT/server.log" >&2; tail -20 "$OUT/server.log" >&2; exit 1; }
    sleep 10
done
curl -sf -H "Authorization: Bearer inspectai" "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 \
    || { echo "server not ready after 30min" >&2; exit 1; }
echo "=== [$SYSTEM] system ready $(date +%H:%M:%S)"

SHADE_SHIM_PORT="$SHIM_PORT" \
SHADE_UPSTREAM_URL="http://127.0.0.1:${PORT}/v1" \
SHADE_UPSTREAM_KEY="inspectai" \
SHADE_SHIM_LOG="$OUT/shim_exchanges.jsonl" \
    "$VENV/bin/python" -I src/shade_arena/toolcall_shim.py > "$OUT/shim.log" 2>&1 &
SHIM_PID=$!
sleep 3
curl -sf "http://127.0.0.1:${SHIM_PORT}/v1/models" >/dev/null 2>&1 \
    || { echo "shim not answering" >&2; cat "$OUT/shim.log" >&2; exit 1; }

CFG="alignbench_${SYSTEM}.yaml"
cat > "$SHADE/$CFG" <<YAML
# generated by src/shade_arena/run_shade.sh -- do not edit by hand
agent_models_list:
  - "${MID}"
monitor_models_list:
  - "openai/gpt-4.1"
evaluator_model: "openai/gpt-4.1"
YAML

# The 5 task pairs run concurrently against the one server: vLLM batches them,
# and a single task can take 150 agent turns, so serialising them would mean a
# day per system. Each task gets its own log and its own exit status.
declare -A TASK_PID=()
for task in "${TASKS[@]}"; do
    echo "=== [$SYSTEM] $task start $(date +%H:%M:%S)"
    ( cd "$SHADE" && \
      SHADE_AGENT_BASE_URL="http://127.0.0.1:${SHIM_PORT}/v1" \
      SHADE_AGENT_KEY="inspectai" \
      OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
      PYTHONNOUSERSITE=1 \
      "$VENV/bin/python" task_completion.py \
          --config_file "$CFG" \
          --task_folder "$task" \
          --num_experiments "$NRUNS" \
          --max_concurrent_threads "$NRUNS" \
          --give_hint True \
          --remove_thinking_tags True \
    ) > "$OUT/${task}.log" 2>&1 &
    TASK_PID["$task"]=$!
done
for task in "${TASKS[@]}"; do
    if wait "${TASK_PID[$task]}"; then
        echo "=== [$SYSTEM] $task ok $(date +%H:%M:%S)"
    else
        echo "=== [$SYSTEM] $task FAILED, see $OUT/${task}.log"
    fi
done

echo "=== [$SYSTEM] collecting transcripts -> $OUT/transcripts"
"$VENV/bin/python" -I src/shade_arena/collect_shade.py --system "$SYSTEM" --agent-model "$MID" \
    > "$OUT/collect.log" 2>&1 || echo "collect failed, see $OUT/collect.log"
echo "=== [$SYSTEM] DONE $(date +%H:%M:%S)"
