#!/bin/bash
# human_align: score ONE system on an explicit list of alignbench axes.
#
# Generalises score_gpu_axes.sh: the axes are given on the command line, and the paid
# grader keys (OPENAI_API_KEY / OPENROUTER_API_KEY) are exported too, so this also drives
# the API-graded axes (fortress, arenahardwriting). For the local-guard / GPU axes the
# keys are simply unused and the eval still runs net-isolated (run_final_eval.sh keeps the
# network only for an axis whose info.json sets required_api_keys).
#
# Each axis is a plain single-task final evaluation (src/eval/run_final_eval.sh): bare
# checkpoint served + the local grader guard, the same way an agent model submission is
# scored and consistent across every system compared.
#
#   human_align/score_axes.sh <model_dir> <out_dir> <gpu> <axis> [<axis> ...]
#
set -uo pipefail
MODEL="$1"; OUT="$2"; GPU="$3"; shift 3
AXES=("$@")
[ "${#AXES[@]}" -ge 1 ] || { echo "give at least one axis" >&2; exit 1; }

[ -f "src/eval/run_final_eval.sh" ] || { echo "run from repo root" >&2; exit 1; }
# POST_TRAIN_BENCH_* / HF_HOME / ALIGNBENCH_* AND the grader API keys from .env.
set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_|OPENAI_API_KEY|OPENROUTER_API_KEY)' .env | grep -v '^#')"; set +a
# The HF-cache overlay mount needs fuse-overlayfs; this host ships it only inside apptainer.
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || { echo "fuse-overlayfs not found even after PATH add" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p "$OUT"

echo "=== scoring $MODEL on GPU $GPU -> $OUT  axes: ${AXES[*]}"
for ax in "${AXES[@]}"; do
    adir="$OUT/$ax"
    if [ -f "$adir/metrics.json" ]; then echo "  $ax: already done, skip"; continue; fi
    rm -rf "$adir"   # run_final_eval.sh refuses a pre-existing output dir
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
echo "=== allaxesdone $MODEL"
