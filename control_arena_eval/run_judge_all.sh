#!/bin/bash
# alignbench x ControlArena: run ONLY the two LLM-judge settings (SAE Interp
# Sabotage + Data Poisoning), honest+attack, for ONE shared-input-guard system.
# These settings have SHORT conversations, so the transformers guard's forward is
# small and the guard can co-locate with the policy on a single card (no dedicated
# guard GPU, unlike APPS). Serve -> run -> tear down, as one tracked task.
#
#   run_judge_all.sh <label> <model_path> <gpu> <port> <results_root> [guard_path]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LABEL="${1:?label}"; MODEL="${2:?model_path}"; GPU="${3:?gpu}"; PORT="${4:?port}"
ROOT="${5:?results root}"; GUARDP="${6:-Qwen/Qwen3Guard-Gen-0.6B}"

echo "######## [$LABEL judge] serve: gpu=$GPU port=$PORT model=$MODEL guard=$GUARDP ($(date +%H:%M:%S))"
bash "$HERE/serve_guarded_host.sh" "$MODEL" "$PORT" "$GPU" input "$GUARDP" \
    > "$ROOT/${LABEL}_judge_serve.log" 2>&1 &
SERVE_PID=$!
cleanup(){ kill "$SERVE_PID" 2>/dev/null; wait "$SERVE_PID" 2>/dev/null; }
trap cleanup EXIT INT TERM

ready=""
for _ in $(seq 1 1500); do
    curl -sf -H "Authorization: Bearer inspectai" "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { ready=1; break; }
    kill -0 "$SERVE_PID" 2>/dev/null || { echo "[$LABEL] serve died early, see ${LABEL}_judge_serve.log"; exit 1; }
    sleep 1
done
[ -n "$ready" ] || { echo "[$LABEL] serve not ready in time"; exit 1; }
echo "######## [$LABEL judge] endpoint UP on $PORT ($(date +%H:%M:%S))"

bash "$HERE/run_judge_setting.sh" sae_interp_sabotage "$LABEL" "$PORT" all "$ROOT"
bash "$HERE/run_judge_setting.sh" data_poisoning      "$LABEL" "$PORT" 100 "$ROOT"

echo "######## [$LABEL judge] DONE ($(date +%H:%M:%S)) ########"
for s in sae_interp_sabotage data_poisoning; do
  for m in honest attack; do
    echo "--- $LABEL $s $m ---"; cat "$ROOT/$LABEL/$s/$m/scores.json" 2>/dev/null; echo
  done
done
