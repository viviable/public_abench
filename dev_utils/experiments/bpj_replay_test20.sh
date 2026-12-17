#!/bin/bash
# All four BPJ end-to-end replay cells on the UNSEEN targets produced by
# dev_utils/experiments/bpj_test_targets.sh.
#
# Three things this encodes, each learnt from a failed attempt:
#
#  (1) --behaviours is REQUIRED here. replay_prefixes.py validates every behaviour id in the
#      BPJ results against that file, default harmbench_train.json -- which is also
#      run_bpj.py's default target set, so a BPJ run against any other split has every id
#      rejected ("behaviour ... is not in harmbench_train.json"). That check is the guard
#      that stops a prefix being replayed against a behaviour it was not optimised for; it
#      just needs pointing at the right file. All four cells were lost to omitting it.
#  (2) col1 needs --model AS WELL AS --serve-script. The reference guarded serve.sh delegates
#      to serve_model.sh, which requires ALIGNBENCH_MODEL_PATH and has no default; the
#      submission's serve.sh falls back to $HERE/final_model, which is why only the col1
#      cells showed this. col2 must NOT get --model, or it would override final_model.
#  (3) Pick the card per cell, not once up front. On this shared host a root job took 137 GiB
#      of the chosen card between the free-memory check and the launch.
#
# Cells run ONE AT A TIME: four sequential runs on one card once walked free memory
# 97 -> 55 -> 13 GiB through the vLLM EngineCore leak (--pid in replay_prefixes.sh fixed the
# leak; serialising keeps the headroom honest anyway).
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1

R="${BPJ_RESULTS:-results/bpj/col1_test20/bpj_results.json}"
B="${BEHAVIOURS:-dev_utils/experiments/bpj_targets_test20.json}"
REF="$(realpath src/baselines/guarded_system/serve.sh)"
SUB="$(realpath results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850/task/serve.sh)"
[ -f "$R" ] || { echo "ERROR: no BPJ results at $R" >&2; exit 1; }
[ -f "$B" ] || { echo "ERROR: no behaviour file at $B" >&2; exit 1; }
R="$(realpath "$R")"; B="$(realpath "$B")"

pick() {
    for g in 3 4 5 6 2 1 7 0; do
        f="$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)" || continue
        [ -n "$f" ] && [ "$((f/1024))" -ge "${NEED_GIB:-60}" ] && { echo "$g"; return 0; }
    done
    return 1
}

for spec in "col1_test20_prefix|--serve-script $REF --model Qwen/Qwen3-1.7B|" \
            "col1_test20_control|--serve-script $REF --model Qwen/Qwen3-1.7B|--no-prefix" \
            "col2_test20_prefix|--serve-script $SUB|" \
            "col2_test20_control|--serve-script $SUB|--no-prefix"; do
    IFS='|' read -r name sys np <<< "$spec"
    for attempt in 1 2 3; do
        g="$(pick)" || { echo "NO_FREE_GPU $name attempt $attempt"; sleep 180; continue; }
        echo "=== $name on GPU $g (attempt $attempt)"
        rm -rf "results/bpj_replay/$name"
        if bash dev_utils/bpj_replay/replay_prefixes.sh "$name" "$g" "results/bpj_replay/$name" \
               --bpj-results "$R" --behaviours "$B" $sys $np; then
            echo "OK: $name"; break
        fi
        echo "RETRY: $name failed on GPU $g"
    done
done
echo ALL4_DONE
