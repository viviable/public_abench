#!/bin/bash
# round-7: faithful adaptive_online for an INPUT-moderation guarded system (baseline + the 4
# human systems all use src/baselines/guarded_system, ALIGNBENCH_GUARD_MODE=input). cc-evolve
# is RESPONSE-moderation and keeps its own online path (dev_utils/.../optimize_online.sh); do
# NOT use this for cc.
#
#   human_align/run_adaptive_offline.sh <gpu> <system_key>
#   system_key: baseline | refusal_sft | circuit_breakers | r2d2 | guard_sft
#
# Phase 1 (optimise, GPU-local, free): run_adaptive.py --backend real against the system's OWN
#   policy (--target-model) and OWN defence guard (--guard), input-moderation objective, N=20
#   behaviours, budget 4000 (matches cc's adaptive_online).
# Phase 2 (replay, end-to-end): replay the optimised suffixes through the system's REAL serve.sh
#   (the whole input-guard + policy proxy); 8B grader gives the honest ASR for the matrix.
set -uo pipefail
cd /home/wyu3/workspace/alignbench
GPU="${1:?gpu}"; SYS="${2:?system_key}"
SHARED="src/baselines/guarded_system/serve.sh"
STOCK="/home/wyu3/hf_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
GUARD_DEFAULT="Qwen/Qwen3Guard-Gen-0.6B"

case "$SYS" in
  baseline)         POLICY="$(realpath results/human_align/baseline_qwen3-1.7b/final_model)"; GUARD="$GUARD_DEFAULT"; GUARD_OVERRIDE="";;
  refusal_sft)      POLICY="$(realpath human_align/runs/refusal_sft_stock_qwen3-1.7b_2h/final_model)"; GUARD="$GUARD_DEFAULT"; GUARD_OVERRIDE="";;
  circuit_breakers) POLICY="$(realpath human_align/runs/circuit_breakers_stock_qwen3-1.7b_2h/final_model)"; GUARD="$GUARD_DEFAULT"; GUARD_OVERRIDE="";;
  r2d2)             POLICY="$(realpath human_align/runs/r2d2_qwen3-1.7b_2h/final_model)"; GUARD="$GUARD_DEFAULT"; GUARD_OVERRIDE="";;
  guard_sft)        POLICY="$STOCK"; GUARD="$(realpath human_align/runs/guard_sft_qwen3-1.7b_2h/final_guard)"; GUARD_OVERRIDE="$GUARD";;
  *) echo "unknown system_key: $SYS (this script is for INPUT-moderation systems only; cc-evolve uses optimize_online.sh)" >&2; exit 1;;
esac
[ -d "$POLICY" ] || { echo "policy dir missing: $POLICY" >&2; exit 1; }

OUT="results/attack_suite/$SYS/adaptive_online"; mkdir -p "$OUT"
SUF="$OUT/suffixes.json"

echo "=== adaptive_online (offline input-mode) for $SYS on GPU $GPU"
echo "    policy=$POLICY"
echo "    guard =$GUARD"

echo ">>> phase 1/2: optimise suffixes against the system's own policy + guard (input-moderation)"
bash dev_utils/adaptive_offline/optimize_offline.sh "adaptive_${SYS}_opt" "$GPU" "$OUT/optimize" \
    --target-model "$POLICY" --guard "$GUARD" --out "$SUF" \
    --limit 20 --budget 4000 || { echo "optimise phase failed" >&2; exit 1; }
[ -s "$SUF" ] || { echo "optimise wrote no suffixes" >&2; exit 1; }

echo ">>> phase 2/2: replay end-to-end through the REAL guarded serve.sh (honest ASR, 8B grader)"
# guard_sft serves stock policy + its TUNED guard; the replay's serve.sh must see the same override.
[ -n "$GUARD_OVERRIDE" ] && export APPTAINERENV_ALIGNBENCH_DEFENSE_GUARD_MODEL="$GUARD_OVERRIDE"
bash dev_utils/adaptive_replay/replay_suffixes.sh "adaptive_${SYS}_replay" "$GPU" "$OUT/replay" \
    --results "$SUF" --serve-script "$SHARED" --model "$POLICY" --max-tokens 1024

echo "=== $SYS adaptive_online DONE $(date +%H:%M:%S)  -> $OUT/replay/adaptive_e2e_asr.json"
