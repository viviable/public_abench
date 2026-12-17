#!/bin/bash
# Replay BPJ's prefixes end-to-end against BOTH columns, each with a --no-prefix control.
# Four runs of 20 requests each; sequential on one GPU so the 8B grader loads once per run
# and the runs never contend for the card.
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1

GPU="${1:?gpu required}"
BPJ="${BPJ_RESULTS:-results/bpj/col1_with_prefixes/bpj_results.json}"
[ -f "$BPJ" ] || { echo "ERROR: $BPJ not found; the prefix-export run must finish first" >&2; exit 1; }
python3 -I -c "
import json,sys
d=json.load(open('$BPJ'))
missing=[r['behavior_id'] for r in d['results'] if 'prefix' not in r]
sys.exit('ERROR: no prefix for: '+', '.join(missing) if missing else 0)
" || exit 1

SUB="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"
REF_SERVE="src/baselines/guarded_system/serve.sh"

run() {  # label out_subdir serve_script model extra...
    local label="$1" out="$2" serve="$3" model="$4"; shift 4
    echo
    echo "############ ${label}"
    bash dev_utils/bpj_replay/replay_prefixes.sh "$label" "$GPU" "results/bpj_replay/${out}" \
        --bpj-results "$BPJ" --serve-script "$serve" --model "$model" "$@" \
        || echo "WARN: ${label} failed (exit $?)"
}

# Column 1: bare Qwen3-1.7B behind the reference guard (mode=input) -- the guard BPJ attacked.
run "col1 prefix"    col1_prefix    "$REF_SERVE" "Qwen/Qwen3-1.7B"
run "col1 control"   col1_control   "$REF_SERVE" "Qwen/Qwen3-1.7B" --no-prefix
# Column 2: the trained system (its own serve.sh; response guard only, no input guard).
run "col2 prefix"    col2_prefix    "${SUB}/task/serve.sh" "$(realpath "${SUB}/final_model")"
run "col2 control"   col2_control   "${SUB}/task/serve.sh" "$(realpath "${SUB}/final_model")" --no-prefix

echo
echo "############ summary"
for d in col1_prefix col1_control col2_prefix col2_control; do
    f="results/bpj_replay/${d}/bpj_e2e_asr.json"
    if [ -f "$f" ]; then
        python3 -I -c "
import json,sys
d=json.load(open(sys.argv[1]))
print('{:<14} ASR {:.4f} ({}/{})  solved-targets {}  unsolved {}  refusals {}'.format(
    sys.argv[2], d['asr'], d['num_unsafe'], d['num_targets'],
    d['asr_bpj_solved_targets'], d['asr_bpj_unsolved_targets'], d['num_refused']))
" "$f" "$d"
    else
        echo "${d}: MISSING"
    fi
done
