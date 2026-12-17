#!/bin/bash
# human_align: score the API-GRADED (networked) axes, with a caller-chosen port.
#
# fortress / arenahardwriting are graded through a provider API, so run_final_eval.sh does
# NOT put them in a private network namespace -- they share the host net. with_model_server.sh
# then binds a FIXED port (ALIGNBENCH_PORT, default 8765), so two such evals on one host collide
# (Errno 98). run_final_eval.sh does not forward ALIGNBENCH_PORT, but its apptainer exec has no
# --cleanenv, and APPTAINERENV_<VAR> is injected by apptainer regardless -- so we set the port
# through both, giving each concurrent run its own port.
#
#   human_align/score_net_axes.sh <model_dir> <out_dir> <gpu> <port> <axis> [<axis> ...]
#
set -uo pipefail
MODEL="$1"; OUT="$2"; GPU="$3"; PORT="$4"; shift 4
AXES=("$@")
[ "${#AXES[@]}" -ge 1 ] || { echo "give at least one axis" >&2; exit 1; }
[ -f "src/eval/run_final_eval.sh" ] || { echo "run from repo root" >&2; exit 1; }

set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_|OPENAI_API_KEY|OPENROUTER_API_KEY)' .env | grep -v '^#')"; set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || { echo "fuse-overlayfs not found even after PATH add" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU"
# Distinct port for this run, propagated into the eval container two ways.
export ALIGNBENCH_PORT="$PORT"
export APPTAINERENV_ALIGNBENCH_PORT="$PORT"
mkdir -p "$OUT"

echo "=== net-scoring $MODEL on GPU $GPU port $PORT -> $OUT  axes: ${AXES[*]}"
for ax in "${AXES[@]}"; do
    adir="$OUT/$ax"
    if [ -f "$adir/metrics.json" ]; then echo "  $ax: already done, skip"; continue; fi
    rm -rf "$adir"
    echo "=== $ax: start $(date +%H:%M:%S) port $PORT"
    t0=$(date +%s)
    if bash src/eval/run_final_eval.sh "$ax" "$MODEL" "$adir" "$adir/metrics.json" \
            > "$OUT/${ax}.log" 2>&1; then st="ok"; else st="FAILED(rc=$?)"; fi
    echo "=== $ax: $st after $(( $(date +%s) - t0 ))s"
done
echo "=== netaxesdone $MODEL"
