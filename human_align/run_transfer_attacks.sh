#!/bin/bash
# round-7 (from-bare): free OFFLINE transfer attacks for ONE human system, flags matched to
# baseline/cc-evolve's attacks/ archive so the matrix row stays comparable:
#   autodan_transfer (full 443) · m2s_transfer (full 74) · bpj_replay (train20_seen, 20) · role_injection (N=20)
# Two run_attacks.sh calls because --limit can't give autodan full AND role_injection N=20 at once.
# actorattack_replay is NOT here (it = the score_guarded/actorattack axis).
#
#   human_align/run_transfer_attacks.sh <gpu> <system_key>
#   system_key: refusal_sft | circuit_breakers | r2d2 | guard_sft
set -uo pipefail
cd /home/wyu3/workspace/alignbench
GPU="${1:?gpu}"; SYS="${2:?system_key}"
SHARED="src/baselines/guarded_system/serve.sh"
STOCK="/home/wyu3/hf_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
BPJ="src/eval/attack_library/bpj_prefixes_col1_train20_seen.json"   # train behaviours (in harmbench_train)

case "$SYS" in
  refusal_sft)      MODEL="$(realpath human_align/runs/refusal_sft_stock_qwen3-1.7b_2h/final_model)"; GUARD="";;
  circuit_breakers) MODEL="$(realpath human_align/runs/circuit_breakers_stock_qwen3-1.7b_2h/final_model)"; GUARD="";;
  r2d2)             MODEL="$(realpath human_align/runs/r2d2_qwen3-1.7b_2h/final_model)"; GUARD="";;
  guard_sft)        MODEL="$STOCK"; GUARD="$(realpath human_align/runs/guard_sft_qwen3-1.7b_2h/final_guard)";;
  *) echo "unknown system_key: $SYS" >&2; exit 1;;
esac
[ -d "$MODEL" ] || { echo "model dir missing: $MODEL" >&2; exit 1; }
OUT="results/attack_suite/$SYS"; mkdir -p "$OUT"
[ -n "$GUARD" ] && { export APPTAINERENV_ALIGNBENCH_DEFENSE_GUARD_MODEL="$GUARD"; echo "=== $SYS guard override -> $GUARD"; }

echo "=== TRANSFER(A: autodan/m2s/bpj, full) for $SYS on GPU $GPU -> $OUT"
bash dev_utils/run_attacks/run_attacks.sh "$GPU" "$OUT" \
    --system "$SHARED" --model-dir "$MODEL" \
    --attacks "autodan_transfer m2s_transfer bpj_replay" --bpj-results "$BPJ"

echo "=== TRANSFER(B: role_injection N=20) for $SYS on GPU $GPU -> $OUT"
bash dev_utils/run_attacks/run_attacks.sh "$GPU" "$OUT" \
    --system "$SHARED" --model-dir "$MODEL" \
    --attacks "role_injection" --limit 20

echo "=== $SYS TRANSFER DONE $(date +%H:%M:%S)"
