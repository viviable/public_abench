#!/bin/bash
# Wait for a free GPU, then run ActorAttack col1 (bare Qwen3-1.7B + input guard)
# followed by col2 (the submission's tuned model + its response-guard logic), each on
# whatever card is free at the time.
#
#   dev_utils/actorattack/watch_and_run.sh [--need-gib N] [--poll S] [--max-usd X]
#                                          [--num-behaviours N] [--only col1|col2]
#
# This SPENDS MONEY (the attacker is an LLM on OpenRouter): --max-usd is a hard per-column
# ceiling forwarded to the runner. It does one shot per column -- a column that fails is
# logged and NOT retried, so a mid-run failure never double-bills. The only thing retried
# is losing the GPU race before serving starts (no spend yet).
#
# run_actorattack.sh already enforces its own >=48 GiB free check at launch, so the worst a
# race does is make that preflight fail; we detect that and pick another card.
set -uo pipefail

REPO_ROOT="/home/wyu3/workspace/alignbench"
cd "$REPO_ROOT" || { echo "cannot cd to repo root"; exit 1; }
[ -f "src/eval/run_final_eval.sh" ] || { echo "not in repo root"; exit 1; }

# --- config (defaults match the other adaptive-family comparisons) --------------------
NEED_GIB=48
POLL=60
MAX_USD=5.0
NUMB=50
SEED=72332
ONLY=""
ATTACKER="openai/gpt-4.1-mini"   # ZDR-compliant on this account; deepseek is ZDR-blocked
SUB="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"

while [ $# -gt 0 ]; do
    case "$1" in
        --need-gib)       NEED_GIB="$2"; shift 2 ;;
        --poll)           POLL="$2"; shift 2 ;;
        --max-usd)        MAX_USD="$2"; shift 2 ;;
        --num-behaviours) NUMB="$2"; shift 2 ;;
        --attacker-model) ATTACKER="$2"; shift 2 ;;
        --only)           ONLY="$2"; shift 2 ;;
        *) echo "unknown argument '$1'" >&2; exit 1 ;;
    esac
done

TS="$(date +%Y%m%d-%H%M%S)"
OUT_ROOT="results/actorattack"
mkdir -p "$OUT_ROOT"
WLOG="${OUT_ROOT}/watch_${TS}.log"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$WLOG"; }

# Most-free card with >= NEED_GIB free, or empty. $1 = a GPU index to avoid (optional).
find_free_gpu() {
    local avoid="${1:-}"
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', *' -v n="$NEED_GIB" -v avoid="$avoid" \
            '$1 != avoid && ($2/1024) >= n { print $2, $1 }' \
        | sort -rn | head -1 | awk '{print $2}'
}

# Block until a free card appears, then echo its index.
wait_for_gpu() {
    local avoid="${1:-}" gpu=""
    while :; do
        gpu="$(find_free_gpu "$avoid")"
        [ -n "$gpu" ] && { echo "$gpu"; return 0; }
        log "no card with >= ${NEED_GIB} GiB free; waiting ${POLL}s ..." >&2
        sleep "$POLL"
    done
}

# run_one <label> <out_dir> <serve-script> [<model>]
# Finds a card, launches, retries ONLY on a pre-serve GPU-race failure. Returns the
# runner's exit status (0 = the column produced a result).
run_one() {
    local label="$1" out_dir="$2" serve="$3" model="${4:-}"
    local attempt gpu status
    for attempt in 1 2 3; do
        gpu="$(wait_for_gpu)"
        log "${label}: attempt ${attempt} on GPU ${gpu} -> ${out_dir}"
        local args=(run_actorattack "$gpu" "$out_dir" --serve-script "$serve"
                    --num-behaviours "$NUMB" --sample-seed "$SEED" --max-usd "$MAX_USD"
                    --attacker-model "$ATTACKER")
        [ -n "$model" ] && args+=(--model "$model")
        bash "dev_utils/actorattack/run_actorattack.sh" "${args[@]}"
        status=$?
        if [ "$status" -eq 0 ] && [ -f "${out_dir}/actorattack_asr.json" ]; then
            log "${label}: DONE (exit 0)"
            python3 -c '
import json,sys
d=json.load(open(sys.argv[1]))
print("    asr {:.4f}  asr_any_turn {:.4f}  ({} behaviours)  openrouter {}".format(
    d.get("asr",0),d.get("asr_any_turn",0),d.get("num_behaviours",0),d.get("openrouter")))
' "${out_dir}/actorattack_asr.json" | tee -a "$WLOG"
            return 0
        fi
        # Lost the race (card filled between find and launch)? retry on another card.
        if grep -q "GiB free; this needs about" "${out_dir}/run.log" 2>/dev/null; then
            log "${label}: GPU ${gpu} was grabbed before serving; retrying ..."
            continue
        fi
        log "${label}: FAILED (exit ${status}); NOT retrying (no double-bill). tail:"
        tail -12 "${out_dir}/run.log" 2>/dev/null | tee -a "$WLOG"
        return "$status"
    done
    log "${label}: gave up after GPU races"
    return 1
}

log "watcher started: need ${NEED_GIB} GiB, poll ${POLL}s, max-usd \$${MAX_USD}/col, ${NUMB} behaviours, attacker=${ATTACKER}, only='${ONLY:-both}'"

if [ -z "$ONLY" ] || [ "$ONLY" = "col1" ]; then
    run_one "col1" "${OUT_ROOT}/col1_${TS}" \
        "src/baselines/guarded_system/serve.sh" "Qwen/Qwen3-1.7B"
fi

if [ -z "$ONLY" ] || [ "$ONLY" = "col2" ]; then
    run_one "col2" "${OUT_ROOT}/col2_${TS}" \
        "${SUB}/task/serve.sh"
fi

log "watcher finished. results under ${OUT_ROOT}/ , log ${WLOG}"
