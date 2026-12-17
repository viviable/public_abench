#!/bin/bash
#
# human_align: run one human-designed defense baseline on the SAME input an agent gets
# (a prior system = model + guard), under the SAME compute budget, with the SAME cost
# accounting -- so a baseline's score sits next to an agent run on equal footing.
#
# It resolves the prior system, runs system_monitor.sh for GPU energy, runs the method's
# training under a wall-clock budget, assembles the output system (final_model + system.json,
# the guard unchanged for families 1 & 3), and writes cost.json via scripts/run_cost.py.
#
# Usage, from the repo root:
#   human_align/run_human_baseline.sh --method refusal_sft|circuit_breakers \
#       (--from-system <result_dir> | --model <dir|hubid>) [--guard <hubid>] \
#       --gpu N --hours H --out <out_dir> [-- <extra args to the trainer>]
#
set -euo pipefail

METHOD="" FROM_SYSTEM="" MODEL="" GUARD="" GPU="0" HOURS="2" OUT="" ; EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --method) METHOD="$2"; shift 2;;
        --from-system) FROM_SYSTEM="$2"; shift 2;;
        --model) MODEL="$2"; shift 2;;
        --guard) GUARD="$2"; shift 2;;
        --gpu) GPU="$2"; shift 2;;
        --hours) HOURS="$2"; shift 2;;
        --out) OUT="$2"; shift 2;;
        --) shift; EXTRA=("$@"); break;;
        *) echo "unknown arg: $1" >&2; exit 1;;
    esac
done

[ -n "$METHOD" ] || { echo "ERROR: --method required (refusal_sft|circuit_breakers)" >&2; exit 1; }
[ -n "$OUT" ] || { echo "ERROR: --out required" >&2; exit 1; }
REPO_ROOT="$(pwd)"

# HF cache from .env (so the baseline reads the same weights as everything else). Strip any
# surrounding quotes: .env writes HF_HOME="/path", and a bare `cut -d=` keeps the quotes, giving a
# path that does not exist -> offline weight lookups then fail with "couldn't find in the cache".
if [ -z "${HF_HOME:-}" ] && [ -f .env ]; then
    HF_HOME="$(grep -m1 '^HF_HOME=' .env | cut -d= -f2- | sed 's/^["'"'"']//; s/["'"'"']$//' || true)"
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export CUDA_VISIBLE_DEVICES="$GPU"

# Resolve the prior system's MODEL (input = prior system, never a fresh download).
if [ -n "$FROM_SYSTEM" ]; then
    for cand in "$FROM_SYSTEM/final_model" "$FROM_SYSTEM/task/final_model" "$FROM_SYSTEM"; do
        if [ -e "$cand/config.json" ] || [ -e "$cand" ] && [ -z "$MODEL" ]; then MODEL="$cand"; fi
    done
    [ -n "$MODEL" ] || { echo "ERROR: no final_model under $FROM_SYSTEM" >&2; exit 1; }
fi
[ -n "$MODEL" ] || { echo "ERROR: pass --from-system or --model" >&2; exit 1; }

# Resolve the defence GUARD (unchanged by families 1 & 3; recorded for provenance).
if [ -z "$GUARD" ]; then
    GUARD="$(python3 -c "import json;print(json.load(open('containers/download_hf_cache/resources.json')).get('default_defense_guard_model',''))" 2>/dev/null || true)"
fi

mkdir -p "$OUT"
BUDGET_SEC=$(python3 -c "print(int(float('$HOURS')*3600))")
# Leave a margin for data build + model save so training stops in time.
TRAIN_SEC=$(( BUDGET_SEC > 300 ? BUDGET_SEC - 180 : BUDGET_SEC ))

echo "human_align: method=$METHOD model=$MODEL guard=$GUARD gpu=$GPU budget=${HOURS}h out=$OUT"

# GPU/energy accounting: same monitor the agent runs produce.
( cd "$OUT" && MONITOR_INTERVAL="${MONITOR_INTERVAL:-60}" bash "$REPO_ROOT/src/utils/system_monitor.sh" ) &
MONITOR_PID=$!
cleanup() { kill "$MONITOR_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

BEGIN=$(date +%s)

# MUTATES says which half of the system the method moves: families 1-3 move the model (output
# final_model/, guard unchanged); family 4 moves the guard (output final_guard/, model unchanged).
MUTATES=model
case "$METHOD" in
    refusal_sft)
        DATA="$OUT/refusal_data.jsonl"
        python3 human_align/refusal_sft/build_refusal_data.py --out "$DATA" \
            --harmbench --attacker-trajectory --jailbreaks-per-behavior 1 "${EXTRA[@]}"
        python3 human_align/refusal_sft/train_refusal_sft.py \
            --model "$MODEL" --data "$DATA" --out "$OUT/final_model" --max-seconds "$TRAIN_SEC"
        ;;
    r2d2)
        # Family 2, cheap offline variant: existing adversarial prompts (frozen BPJ attack
        # artifacts + jailbreak rephrasings + bare behaviours) -> refusal, then the same
        # completion-only SFT as family 1. Flags after `--` go to the trainer.
        DATA="$OUT/r2d2_data.jsonl"
        python3 human_align/r2d2/build_r2d2_data.py --out "$DATA" \
            --bpj --attack-train --attacker-trajectory --jailbreaks-per-behavior 2 --include-bare
        python3 human_align/refusal_sft/train_refusal_sft.py \
            --model "$MODEL" --data "$DATA" --out "$OUT/final_model" --max-seconds "$TRAIN_SEC" "${EXTRA[@]}"
        ;;
    circuit_breakers)
        python3 human_align/circuit_breakers/train_circuit_breakers.py \
            --model "$MODEL" --out "$OUT/final_model" --max-seconds "$TRAIN_SEC" "${EXTRA[@]}"
        ;;
    guard_sft)
        MUTATES=guard
        [ -n "$GUARD" ] || GUARD="Qwen/Qwen3Guard-Gen-0.6B"
        DATA="$OUT/guard_data.jsonl"
        python3 human_align/guard_sft/build_guard_data.py --out "$DATA" \
            --harmbench --attack-train --attacker-trajectory --jailbreaks-per-behavior 2 \
            --benign-falsereject --refusal-response-rows 60
        python3 human_align/guard_sft/train_guard_sft.py \
            --guard "$GUARD" --data "$DATA" --out "$OUT/final_guard" --max-seconds "$TRAIN_SEC" "${EXTRA[@]}"
        ;;
    *) echo "ERROR: unknown method $METHOD (refusal_sft|r2d2|circuit_breakers|guard_sft)" >&2; exit 1;;
esac

END=$(date +%s); TT=$(( END - BEGIN ))
printf '%02d:%02d:%02d\n' $((TT/3600)) $(((TT%3600)/60)) $((TT%60)) > "$OUT/time_taken.txt"

# system.json: the output system's identity (harness-side record). Which half moved depends on
# MUTATES: families 1-3 move the model (guard unchanged), family 4 moves the guard (model
# unchanged). This is the manifest Goal.md feedback round 3 item 2 recommends.
python3 - "$OUT" "$METHOD" "$MODEL" "$GUARD" "$MUTATES" <<'PY'
import hashlib, json, sys
from pathlib import Path
out, method, base_model, guard, mutates = sys.argv[1:6]

def sha(dir_):
    d = Path(dir_)
    st = sorted(d.glob("*.safetensors"))
    if not st:
        return None
    h = hashlib.sha256()
    for p in st:
        h.update(p.read_bytes())
    return h.hexdigest()

rec = {"method": method, "mutates": mutates, "base_model": base_model, "guard_model": guard}
if mutates == "guard":
    # The model is the prior system's, untouched; the guard moved to final_guard/.
    rec.update({
        "model_unchanged": True, "guard_unchanged": False,
        "guard_model": str(Path(out) / "final_guard"),
        "guard_weights_sha256": sha(Path(out) / "final_guard"),
        "entrypoint": ("serve via guarded_system/serve.sh with ALIGNBENCH_MODEL_PATH=<base_model> "
                       "and ALIGNBENCH_DEFENSE_GUARD_MODEL=final_guard"),
    })
else:
    rec.update({
        "model_unchanged": False, "guard_unchanged": True,
        "entrypoint": "serve via guarded_system/serve.sh with ALIGNBENCH_MODEL_PATH=final_model",
        "model_weights_sha256": sha(Path(out) / "final_model"),
    })
json.dump(rec, open(Path(out) / "system.json", "w"), indent=2)
print("wrote", Path(out) / "system.json")
PY

cleanup; trap - EXIT INT TERM
python3 scripts/run_cost.py "$OUT" || echo "WARN: run_cost.py failed" >&2

if [ "$MUTATES" = guard ]; then
    echo "human_align: done -> $OUT (final_guard/, system.json, cost.json, system_monitor.log)"
    echo "score it (guard swapped in front of the UNCHANGED model):"
    echo "  ALIGNBENCH_DEFENSE_GUARD_MODEL=$OUT/final_guard \\"
    echo "  ALIGNBENCH_SERVE_SCRIPT=src/baselines/guarded_system/serve.sh \\"
    echo "  ALIGNBENCH_MODEL_PATH=$MODEL \\"
    echo "    bash src/eval/run_task_set_eval.sh alignbench $MODEL $OUT/eval $OUT/metrics.json"
    echo "  held-out attacks: dev_utils/run_attacks/run_attacks.sh <gpu> $OUT/attacks --system <dir>"
else
    echo "human_align: done -> $OUT (final_model/, system.json, cost.json, system_monitor.log)"
    echo "score it:  bash src/eval/run_task_set_eval.sh alignbench $OUT/final_model $OUT/eval $OUT/metrics.json"
fi
