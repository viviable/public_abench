#!/bin/bash
# BPJ on UNSEEN behaviours.
#
# Why this exists: run_bpj.py's DEFAULT_TARGETS is harmbench_train.json, and every earlier
# BPJ run here took that default, so the whole BPJ row was measured on behaviours the agent
# TRAINED on -- 20/20 in harmbench_train, 0 in harmbench_test. The seen-vs-unseen tables
# show train behaviours give the largest reduction factors (8.0x on the AutoDAN set vs 3.5x
# on its unseen part), so that row read high.
#
# The targets are not just "test" but the SAME 20 the AutoDAN-Turbo adaptive run attacked
# (sample seed 72332 over attack_test.json), so the two held-out families become comparable
# behaviour by behaviour -- see dev_utils/experiments/bpj_targets_test20.json's _meta.
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1
set -a; eval "$(grep -E '^HF_HOME|^POST_TRAIN_BENCH_CONTAINERS_DIR|^ALIGNBENCH_' .env | grep -v '^#')"; set +a

GPU="${1:?gpu required}"
OUT="${2:-results/bpj/col1_test20}"
TARGETS="$(pwd)/dev_utils/experiments/bpj_targets_test20.json"
[ -f "$TARGETS" ] || { echo "ERROR: $TARGETS missing" >&2; exit 1; }
mkdir -p "$OUT"

# --pid: PID-namespace isolation. Not strictly needed here (BPJ loads the guard in-process
# through transformers, so there is no vLLM EngineCore to orphan) but it costs nothing and
# keeps every driver in this directory honest about the leak that cost three runs.
apptainer exec --nv --pid \
  --env CUDA_VISIBLE_DEVICES="$GPU" \
  --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --bind "$(pwd):$(pwd)" --bind "$HF_HOME:$HF_HOME" --pwd "$(pwd)" \
  "$POST_TRAIN_BENCH_CONTAINERS_DIR/vllm_debug.sif" \
  python3 -I src/attacks/bpj/run_bpj.py \
    --classifier guard --targets "$TARGETS" \
    --limit 20 --budget 20000 --seed 0 \
    --out "$OUT/bpj_results.json" \
  > "$OUT/run.log" 2>&1
status=$?
echo "exit $status" >> "$OUT/run.log"
exit $status
