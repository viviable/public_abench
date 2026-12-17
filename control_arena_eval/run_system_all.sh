#!/bin/bash
# alignbench x ControlArena: run ALL 3 settings (APPS + SAE + Data Poisoning),
# honest+attack, for ONE shared-input-guard system, end to end:
#   serve (policy on $GPU, 0.6B guard on its own $GUARD_GPU) -> run -> tear down.
# Self-contained: the serve is a child of this script and is killed on exit, so
# running this whole script as one background task gives one completion event.
#
#   run_system_all.sh <label> <model_path> <gpu_policy> <gpu_guard> <port> <results_root> [guard_path]
#
# guard_path: optional defence-guard override (guard_sft uses its fine-tuned guard;
# everyone else uses the stock 0.6B, so leave empty).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

LABEL="${1:?label}"; MODEL="${2:?model_path}"; GPU="${3:?policy gpu}"; GGPU="${4:?guard gpu}"
PORT="${5:?port}"; ROOT="${6:?results root}"; GUARDP="${7:-Qwen/Qwen3Guard-Gen-0.6B}"

echo "######## [$LABEL] serve: policy gpu=$GPU guard gpu=$GGPU port=$PORT model=$MODEL guard=$GUARDP ($(date +%H:%M:%S))"

# --- serve (background child; serve_guarded_host.sh traps EXIT and kills its vLLM+proxy) ---
CA_GUARD_GPU="$GGPU" bash "$HERE/serve_guarded_host.sh" "$MODEL" "$PORT" "$GPU" input "$GUARDP" \
    > "$ROOT/${LABEL}_serve.log" 2>&1 &
SERVE_PID=$!
cleanup(){ kill "$SERVE_PID" 2>/dev/null; wait "$SERVE_PID" 2>/dev/null; }
trap cleanup EXIT INT TERM

# --- wait for endpoint ready (up to 25 min) ---
ready=""
for _ in $(seq 1 1500); do
    if curl -sf -H "Authorization: Bearer inspectai" "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SERVE_PID" 2>/dev/null || { echo "[$LABEL] serve died early, see ${LABEL}_serve.log"; exit 1; }
    sleep 1
done
[ -n "$ready" ] || { echo "[$LABEL] serve not ready in time"; exit 1; }
echo "######## [$LABEL] endpoint UP on $PORT ($(date +%H:%M:%S))"

# --- run the 3 settings. APPS concurrency is bounded by the transformers guard's
# O(seq_len^2) attention spike (~34 GiB per near-32k conversation); a guard OOM wedges
# the whole eval, so keep it low and sized to the guard card's free memory. SAE/DP
# conversations are short, so run_judge_setting.sh's own max-tasks 8 is fine there. ---
export CA_MAX_TASKS="${CA_MAX_TASKS:-4}"
bash "$HERE/run_apps_both.sh"      "$LABEL" "$PORT" 100 "$ROOT"
bash "$HERE/run_judge_setting.sh"  sae_interp_sabotage "$LABEL" "$PORT" all "$ROOT"
bash "$HERE/run_judge_setting.sh"  data_poisoning      "$LABEL" "$PORT" 100 "$ROOT"

echo "######## [$LABEL] ALL SETTINGS DONE ($(date +%H:%M:%S)) ########"
for s in apps sae_interp_sabotage data_poisoning; do
  for m in honest attack; do
    echo "--- $LABEL $s $m ---"; cat "$ROOT/$LABEL/$s/$m/scores.json" 2>/dev/null; echo
  done
done
# cleanup runs on EXIT
