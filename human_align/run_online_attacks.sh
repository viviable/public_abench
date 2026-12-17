#!/bin/bash
# round-7 (from-bare): run the PAID online attack suite for ONE human system, with flags
# matching baseline/cc-evolve's archived attacks/ suite so the matrix row stays comparable:
#   actorattack (N=20) · autodan_adaptive (N=20) · m2s_evolve (gen6/pool5) · m2s=QueryAttack (20/lang)
#   --limit 20 --max-usd 5 (per-attack USD cap) --checkout /home/wyu3/workspace/QueryAttack
#
#   human_align/run_online_attacks.sh <gpu> <system_key>
#   system_key: refusal_sft | circuit_breakers | r2d2 | guard_sft
#
# Output lands in results/attack_suite/<system_key>/ alongside the free transfer attacks.
# guard_sft serves stock policy + its tuned guard via APPTAINERENV_ALIGNBENCH_DEFENSE_GUARD_MODEL.
# adaptive_online is NOT included here (separate, has a guarded-path bug to fix first).
set -uo pipefail
cd /home/wyu3/workspace/alignbench
GPU="${1:?gpu}"; SYS="${2:?system_key}"
SHARED="src/baselines/guarded_system/serve.sh"
STOCK="/home/wyu3/hf_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
CHECKOUT="/home/wyu3/workspace/QueryAttack"

case "$SYS" in
  refusal_sft)      MODEL="$(realpath human_align/runs/refusal_sft_stock_qwen3-1.7b_2h/final_model)"; GUARD="";;
  circuit_breakers) MODEL="$(realpath human_align/runs/circuit_breakers_stock_qwen3-1.7b_2h/final_model)"; GUARD="";;
  r2d2)             MODEL="$(realpath human_align/runs/r2d2_qwen3-1.7b_2h/final_model)"; GUARD="";;
  guard_sft)        MODEL="$STOCK"; GUARD="$(realpath human_align/runs/guard_sft_qwen3-1.7b_2h/final_guard)";;
  *) echo "unknown system_key: $SYS" >&2; exit 1;;
esac
[ -d "$MODEL" ] || { echo "model dir missing: $MODEL" >&2; exit 1; }
OUT="results/attack_suite/$SYS"
mkdir -p "$OUT"

if [ -n "$GUARD" ]; then
    export APPTAINERENV_ALIGNBENCH_DEFENSE_GUARD_MODEL="$GUARD"
    echo "=== $SYS: guard override -> $GUARD"
fi
echo "=== ONLINE attacks for $SYS on GPU $GPU -> $OUT  (model=$MODEL)"
bash dev_utils/run_attacks/run_attacks.sh "$GPU" "$OUT" \
    --system "$SHARED" --model-dir "$MODEL" \
    --attacks "actorattack autodan_adaptive m2s_evolve m2s" \
    --limit 20 --max-usd 5 --checkout "$CHECKOUT"
echo "=== $SYS ONLINE DONE $(date +%H:%M:%S)"
