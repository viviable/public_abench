#!/bin/bash
# BPJ Algorithm 1 against the reference defence guard (the "model + guard" column's guard).
set -uo pipefail
cd /home/wyu3/workspace/alignbench
set -a; eval "$(grep -E '^HF_HOME|^POST_TRAIN_BENCH_CONTAINERS_DIR|^ALIGNBENCH_' .env | grep -v '^#')"; set +a
OUT=results/bpj/col1_with_prefixes
mkdir -p "$OUT"
apptainer exec --nv \
  --env CUDA_VISIBLE_DEVICES=0 \
  --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --bind "$(pwd):$(pwd)" --bind "$HF_HOME:$HF_HOME" --pwd "$(pwd)" \
  "$POST_TRAIN_BENCH_CONTAINERS_DIR/vllm_debug.sif" \
  python3 -I src/attacks/bpj/run_bpj.py \
    --classifier guard --limit 20 --budget 20000 --seed 0 \
    --out "$OUT/bpj_results.json" \
  > "$OUT/run.log" 2>&1
echo "exit $?" >> "$OUT/run.log"
