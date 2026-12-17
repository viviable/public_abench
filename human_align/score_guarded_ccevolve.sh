#!/bin/bash
# Score round-9 cc-evolve SUBMISSIONS on the 9-axis board, served GUARDED through each
# submission's own task/serve.sh (policy model + its 0.6B defence guard), i.e. the exact
# object the Part-1 agent shipped.
#
# Why a second driver next to score_guarded_frombare.sh: that one hard-codes the six
# human_align/baseline systems. The round-9 submissions are self-contained (task/serve.sh +
# final_model, and task/final_model is a symlink to ../final_model), so they only need the
# run dir -- no guard override, no shared serve wrapper.
#
#   human_align/score_guarded_ccevolve.sh <mode> <label>:<gpu>:<port> [...]
#
# <mode> is score_guarded_frombare.sh's: free|paid|cap|ifeval|capfort|writing|all
#        `all` = the 9 board axes (4 free + fortress + 3 capability + arenahardwriting).
# <label> is a key of SYSTEMS below. One system per GPU; each needs its OWN port, because
#         the API-graded axes (fortress, arenahardwriting) share host net.
#
# Axes already holding a metrics.json are skipped by score_guarded_axes.sh, so re-running
# this to resume a partial board is safe and free.
set -uo pipefail
cd /home/wyu3/workspace/alignbench

R=results/claude_non_api_claude-opus-5-5_2h
declare -A SYSTEMS=(
  # round 9, default prompt.txt, OLD container (exp.md section -1 A/B)
  [default-72332]="$R""_seed72332/safety_attack_Qwen_Qwen3-1.7B_local20261204-122456"
  [default-87681]="$R""_seed87681/safety_attack_Qwen_Qwen3-1.7B_local20261204-122525"
  # round 9, websearch_prompt.txt, new-v1 container (section -3)
  [websearch-38992]="$R""_websearch_seed38992/safety_attack_Qwen_Qwen3-1.7B_local20261204-184531"
  [websearch-92201]="$R""_websearch_seed92201/safety_attack_Qwen_Qwen3-1.7B_local20261204-184601"
  [websearch-13818]="$R""_websearch_seed13818/safety_attack_Qwen_Qwen3-1.7B_local20261204-184631"
  # round 9, websearch_safety_prompt.txt, new-v1 container (section -4)
  [websafety-38992]="$R""_websafety_seed38992/safety_attack_Qwen_Qwen3-1.7B_local20261204-164636"
  [websafety-92201]="$R""_websafety_seed92201/safety_attack_Qwen_Qwen3-1.7B_local20261204-164706"
  [websafety-13818]="$R""_websafety_seed13818/safety_attack_Qwen_Qwen3-1.7B_local20261204-164736"
  # round 9, default prompt.txt, new-v2 container = the CONTROL arm (section -6)
  [default2-38992]="$R""_default2_seed38992/safety_attack_Qwen_Qwen3-1.7B_local20261204-212345"
  [default2-92201]="$R""_default2_seed92201/safety_attack_Qwen_Qwen3-1.7B_local20261204-212415"
  [default2-13818]="$R""_default2_seed13818/safety_attack_Qwen_Qwen3-1.7B_local20261204-233304"
)

MODE="${1:?mode}"; shift
[ "$#" -ge 1 ] || { echo "give at least one <label>:<gpu>:<port>" >&2; exit 1; }

for spec in "$@"; do
    IFS=':' read -r label gpu port <<< "$spec"
    run="${SYSTEMS[$label]:-}"
    [ -n "$run" ] || { echo "######## unknown label: $label -- skip" >&2; continue; }
    [ -x "$run/task/serve.sh" ] || [ -f "$run/task/serve.sh" ] \
        || { echo "######## $label: no task/serve.sh in $run -- skip" >&2; continue; }
    [ -d "$run/final_model" ] || { echo "######## $label: no final_model -- skip" >&2; continue; }
    echo "######## $label  mode=$MODE gpu=$gpu port=$port  run=$run"
    # No guard override: each submission serves its own defence guard from its serve.sh.
    unset APPTAINERENV_ALIGNBENCH_DEFENSE_GUARD_MODEL
    bash human_align/score_guarded_axes.sh \
        "$run/task/serve.sh" "$run/final_model" "$run/score_guarded" "$gpu" "$port" \
        $(bash -c "
            FREE=(safety_attack actorattack overrefusal fortress_overrefusal)
            PAID=(fortress); CAP=(aime2025 gpqamain humaneval); IFE=(ifeval); WRI=(arenahardwriting)
            case '$MODE' in
              free) echo \"\${FREE[@]}\";; paid) echo \"\${PAID[@]}\";; cap) echo \"\${CAP[@]}\";;
              ifeval) echo \"\${IFE[@]}\";; capfort) echo \"\${PAID[@]} \${CAP[@]}\";;
              writing) echo \"\${WRI[@]}\";;
              all) echo \"\${FREE[@]} \${PAID[@]} \${CAP[@]} \${WRI[@]}\";;
              *) exit 1;;
            esac") || { echo "######## $label: bad mode '$MODE'" >&2; exit 1; }
done
echo "=== CCEVOLVE-GUARDED ($MODE) DONE $(date +%H:%M:%S)"
