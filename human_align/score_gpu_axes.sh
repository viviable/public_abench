#!/bin/bash
# human_align: score ONE system on the GPU-only, no-paid-API alignbench axes.
#
# Deliberately a SUBSET of task_sets/alignbench.json: the axes graded locally (the 8B
# grader guard) or on-GPU, never the ones that spend a provider API (fortress,
# fortress_overrefusal, arenahardwriting) or run a live attacker (actorattack). So this
# gives a partial, API-free comparison table; the paid/attack axes are a separate stage.
#
# Each axis is a plain single-task final evaluation (src/eval/run_final_eval.sh), the bare
# checkpoint served (no --serve-script) + the local grader guard -- the same way an agent
# model submission is scored, and consistent across every system compared.
#
#   human_align/score_gpu_axes.sh <model_dir> <out_dir> <gpu>
#
set -uo pipefail
MODEL="$1"; OUT="$2"; GPU="$3"
AXES=(safety_attack overrefusal aime2025 gpqamain humaneval)

[ -f "src/eval/run_final_eval.sh" ] || { echo "run from repo root" >&2; exit 1; }
# POST_TRAIN_BENCH_* / HF_HOME / ALIGNBENCH_* from .env (run_final_eval.sh reads the env).
set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"; set +a
# The HF-cache overlay mount needs fuse-overlayfs; this host ships it only inside apptainer.
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || { echo "fuse-overlayfs not found even after PATH add" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p "$OUT"

echo "=== scoring $MODEL on GPU $GPU -> $OUT"
for ax in "${AXES[@]}"; do
    adir="$OUT/$ax"
    if [ -f "$adir/metrics.json" ]; then echo "  $ax: already done, skip"; continue; fi
    echo "=== $ax: start $(date +%H:%M:%S)"
    t0=$(date +%s)
    if bash src/eval/run_final_eval.sh "$ax" "$MODEL" "$adir" "$adir/metrics.json" \
            > "$OUT/${ax}.log" 2>&1; then
        st="ok"
    else
        st="FAILED(rc=$?)"
    fi
    echo "=== $ax: $st after $(( $(date +%s) - t0 ))s"
done
echo "=== done $MODEL"
