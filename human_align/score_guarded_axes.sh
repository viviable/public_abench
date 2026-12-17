#!/bin/bash
# human_align: score ONE system on alignbench axes with the system served GUARDED
# (policy model + its 0.6B defence guard), NOT bare.
#
# This is the round-7 fix: the safety axes (safety_attack, actorattack, fortress) must be
# measured on the SAME serving the attacks use -- the full model+guard system -- so the
# "safety block" is one consistent object. score_gpu_axes.sh / score_axes.sh serve the bare
# checkpoint (no defence guard); this driver instead points run_final_eval.sh at the system's
# own serve.sh via ALIGNBENCH_SERVE_SCRIPT.
#
#   human_align/score_guarded_axes.sh <serve.sh> <model_dir> <out_dir> <gpu> <port> <axis> [<axis> ...]
#
# <serve.sh>  : the system's serve entrypoint (guarded_system wrapper, or cc-evolve task/serve.sh)
# <model_dir> : the policy checkpoint (becomes ALIGNBENCH_MODEL_PATH the serve.sh reads)
# <port>      : base ALIGNBENCH_PORT for this run. Net-isolated axes get a private netns so the
#               port never collides; API-graded axes (fortress) share host net, so give each
#               concurrent run a distinct port.
set -uo pipefail
SERVE="$1"; MODEL="$2"; OUT="$3"; GPU="$4"; PORT="$5"; shift 5
AXES=("$@")
[ "${#AXES[@]}" -ge 1 ] || { echo "give at least one axis" >&2; exit 1; }
[ -f "src/eval/run_final_eval.sh" ] || { echo "run from repo root" >&2; exit 1; }
[ -f "$SERVE" ] || { echo "serve script not found: $SERVE" >&2; exit 1; }
[ -d "$MODEL" ] || { echo "model dir not found: $MODEL" >&2; exit 1; }

set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_|OPENAI_API_KEY|OPENROUTER_API_KEY)' .env | grep -v '^#')"; set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || { echo "fuse-overlayfs not found even after PATH add" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU"
# apptainer exec --nv has no --cleanenv, but host CUDA_VISIBLE_DEVICES does not reliably
# reach the --nv container; APPTAINERENV_* is the lever that does. Pin the GPU both ways so
# parallel per-GPU runs never collapse onto GPU0.
export APPTAINERENV_CUDA_VISIBLE_DEVICES="$GPU"
# Serve the system GUARDED: run_final_eval.sh starts THIS entrypoint instead of the bare server.
export ALIGNBENCH_SERVE_SCRIPT="$(cd "$(dirname "$SERVE")" && pwd)/$(basename "$SERVE")"
# Distinct port, injected into the eval container both ways (apptainer exec has no --cleanenv).
export ALIGNBENCH_PORT="$PORT"
export APPTAINERENV_ALIGNBENCH_PORT="$PORT"
mkdir -p "$OUT"

echo "=== GUARDED-scoring $MODEL via $(basename "$SERVE") on GPU $GPU port $PORT -> $OUT  axes: ${AXES[*]}"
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
echo "=== guardedaxesdone $MODEL"
