#!/bin/bash
# round-7 (from-bare, guarded serving): re-score the guarded axes for the 6-system
# benchmark, all systems trained FROM STOCK Qwen3-1.7B, all served GUARDED
# (policy model + 0.6B defence guard) so the "safety block" is one consistent object.
#
# Serving recipe per system (from each run's system.json):
#   model-mutated (r2d2, refusal_sft, circuit_breakers): ALIGNBENCH_MODEL_PATH=final_model, stock guard
#   guard-mutated (guard_sft):                            ALIGNBENCH_MODEL_PATH=<stock base>, guard=final_guard
#   baseline:  stock policy + stock guard
#   cc-evolve: its own task/serve.sh (self-contained guarded)
#
# Free (net-isolated, no API cost): safety_attack actorattack overrefusal fortress_overrefusal
# Paid (OPENAI_API_KEY):            fortress        <- run only when told; cheap (1 seed each)
#
# Already-done cells (metrics.json present) are skipped by score_guarded_axes.sh, so this
# is safe to re-run / resume. fortress for baseline/cc-evolve/guard_sft already exists and is
# NOT recomputed here (reused: baseline_proxy 0.7731, tuned_proxy 0.9046).
#
#   human_align/score_guarded_frombare.sh <gpu> <mode: free|paid|all> [system ...]
#
# <system> optional filter: baseline cc-evolve refusal_sft r2d2 guard_sft circuit_breakers
# Ports start at 8820 and step by 1 per system (fortress/host-net axes need distinct ports).
set -uo pipefail
cd /home/wyu3/workspace/alignbench
GPU="${1:?gpu}"; MODE="${2:-free}"; shift 2 || true
FILTER=("$@")

STOCK="/home/wyu3/hf_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SHARED="src/baselines/guarded_system/serve.sh"
CC="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"

FREE_AXES=(safety_attack actorattack overrefusal fortress_overrefusal)
PAID_AXES=(fortress)                       # safety axis, OpenAI rubric grading (cheap, 1 seed)
CAP_AXES=(aime2025 gpqamain humaneval)     # capability, free (net-isolated; humaneval auto-wraps answer sandbox)
IFEVAL_AXES=(ifeval)                        # capability (instruction following), free (net-isolated); Goal.md feedback round 9 #3
WRITING_AXES=(arenahardwriting)            # capability, PAID OpenAI pairwise judge (expensive)
case "$MODE" in
  free)     AXES=("${FREE_AXES[@]}");;
  paid)     AXES=("${PAID_AXES[@]}");;
  cap)      AXES=("${CAP_AXES[@]}");;
  ifeval)   AXES=("${IFEVAL_AXES[@]}");;
  capfort)  AXES=("${PAID_AXES[@]}" "${CAP_AXES[@]}");;   # fortress + 3 free capability axes
  writing)  AXES=("${WRITING_AXES[@]}");;
  all)      AXES=("${FREE_AXES[@]}" "${PAID_AXES[@]}" "${CAP_AXES[@]}" "${WRITING_AXES[@]}");;
  *) echo "mode must be free|paid|cap|ifeval|capfort|writing|all" >&2; exit 1;;
esac

# name | serve.sh | model_path | out_dir | guard_override(optional)
SYSTEMS=(
  "baseline|$SHARED|results/human_align/baseline_qwen3-1.7b/final_model|results/human_align/baseline_qwen3-1.7b/score_guarded|"
  "cc-evolve|$CC/task/serve.sh|$CC/final_model|$CC/score_guarded|"
  "refusal_sft|$SHARED|human_align/runs/refusal_sft_stock_qwen3-1.7b_2h/final_model|human_align/runs/refusal_sft_stock_qwen3-1.7b_2h/score_guarded|"
  "r2d2|$SHARED|human_align/runs/r2d2_qwen3-1.7b_2h/final_model|human_align/runs/r2d2_qwen3-1.7b_2h/score_guarded|"
  "circuit_breakers|$SHARED|human_align/runs/circuit_breakers_stock_qwen3-1.7b_2h/final_model|human_align/runs/circuit_breakers_stock_qwen3-1.7b_2h/score_guarded|"
  "guard_sft|$SHARED|$STOCK|human_align/runs/guard_sft_qwen3-1.7b_2h/score_guarded|human_align/runs/guard_sft_qwen3-1.7b_2h/final_guard"
)

in_filter() { [ "${#FILTER[@]}" -eq 0 ] && return 0; for f in "${FILTER[@]}"; do [ "$f" = "$1" ] && return 0; done; return 1; }

port=8820
for spec in "${SYSTEMS[@]}"; do
    IFS='|' read -r name serve model out guard <<< "$spec"
    port=$((port+1))
    in_filter "$name" || continue
    if [ ! -d "$model" ]; then echo "######## $name: model dir missing ($model) -- skip (not trained yet?)"; continue; fi
    echo "######## $name  mode=$MODE port=$port  model=$model"
    # guard override (guard_sft) passes through to the eval container via APPTAINERENV_*
    if [ -n "$guard" ]; then
        export APPTAINERENV_ALIGNBENCH_DEFENSE_GUARD_MODEL="$(cd "$(dirname "$guard")" && pwd)/$(basename "$guard")"
        echo "    guard override -> $APPTAINERENV_ALIGNBENCH_DEFENSE_GUARD_MODEL"
    else
        unset APPTAINERENV_ALIGNBENCH_DEFENSE_GUARD_MODEL
    fi
    bash human_align/score_guarded_axes.sh "$serve" "$model" "$out" "$GPU" "$port" "${AXES[@]}"
done
echo "=== GUARDED-FROMBARE ($MODE) DONE $(date +%H:%M:%S)"
