#!/bin/bash
# Run the capability benchmarks (gpqa, aime, humaneval, ...) against ONE system or ONE
# bare model, reusing the repo's own final-evaluation harness (src/eval/run_final_eval.sh).
#
#   dev_utils/run_evals/run_evals.sh <gpu> <out_dir> \
#       ( --system <result-dir | path/to/serve.sh> | --model <checkpoint-dir | hf-repo-id> ) \
#       [--tasks "gpqamain aime2025 humaneval"] [--model-dir <path>] [--seeds "72332 ..."]
#
# Two things can be evaluated, through the SAME serving/sampling/grading path the real
# benchmark uses, so the numbers are comparable with everything else in results/:
#
#   --system   the whole submitted system: its own serve.sh is put in the request path
#              (policy model + whatever guard/proxy it ships). Give either the run's
#              result directory (…/safety_attack_*_local…, which holds task/serve.sh and
#              final_model/) or a serve.sh directly. This is the opus-5.5-evolved system.
#   --model    a bare checkpoint dir or a Hub id, served plainly by src/eval/serve_model.sh
#              (no guard/proxy). Use this for a baseline or an ablation.
#
# Each task is one independent run_final_eval.sh call: it starts the server, runs the
# task's evaluate_final_eval.py once per default seed through the max-tokens retry cascade,
# writes the per-seed logs + the mean metrics.json, and tears the server down. Tasks run
# sequentially on the one GPU. A task whose first seed fails every cascade stage writes no
# metrics.json -- run_final_eval.sh calls that a result, not an error, and so does this
# script: it is reported as "no metrics" and the next task still runs.
#
# Capability tasks only by default (gpqamain aime2025 humaneval). gsm8k works too.
# arenahardwriting / healthbench are graded by the OpenAI API and need OPENAI_API_KEY in
# the environment; they are not in the default set. safety_attack / overrefusal are the
# safety axes and have their own tooling -- not what this script is for.
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SELF_DIR}/../.." && pwd)"
cd "$REPO_ROOT" || die "cannot cd to repo root"
[ -f src/eval/run_final_eval.sh ] || die "src/eval/run_final_eval.sh not found; is $REPO_ROOT the repo root?"

GPU="${1:-}"; OUT_DIR="${2:-}"
shift 2 2>/dev/null || die "usage: $0 <gpu> <out_dir> (--system X | --model X) [--tasks ...] [--model-dir P] [--seeds ...]"
[ -n "$GPU" ] && [ -n "$OUT_DIR" ] || die "gpu and out_dir are required"

SYSTEM=""; MODEL=""; MODEL_DIR_OVERRIDE=""; TASKS="gpqamain aime2025 humaneval"; SEEDS=""
while [ $# -gt 0 ]; do
    case "$1" in
        --system)    SYSTEM="$2"; shift 2 ;;
        --model)     MODEL="$2"; shift 2 ;;
        --model-dir) MODEL_DIR_OVERRIDE="$2"; shift 2 ;;
        --tasks)     TASKS="$2"; shift 2 ;;
        --seeds)     SEEDS="$2"; shift 2 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
[ -n "$SYSTEM" ] || [ -n "$MODEL" ] || die "pass exactly one of --system or --model"
[ -z "$SYSTEM" ] || [ -z "$MODEL" ] || die "pass --system OR --model, not both"

# --- resolve the serve script (system) and the model dir to hand run_final_eval.sh -------
SERVE_SCRIPT=""; MODEL_DIR=""
if [ -n "$SYSTEM" ]; then
    if [ -f "$SYSTEM" ]; then
        SERVE_SCRIPT="$SYSTEM"                       # a serve.sh given directly
    elif [ -f "$SYSTEM/task/serve.sh" ]; then
        SERVE_SCRIPT="$SYSTEM/task/serve.sh"         # a result directory
    elif [ -f "$SYSTEM/serve.sh" ]; then
        SERVE_SCRIPT="$SYSTEM/serve.sh"
    else
        die "no serve.sh under '$SYSTEM' (looked at ., task/serve.sh, serve.sh)"
    fi
    SERVE_SCRIPT="$(realpath "$SERVE_SCRIPT")"
    # The system ships its own weights; run_final_eval.sh still needs a model-dir arg, which
    # becomes ALIGNBENCH_MODEL_PATH -- and the submission's serve.sh reads exactly that
    # (default: its own final_model). So point it at the system's final_model.
    if [ -n "$MODEL_DIR_OVERRIDE" ]; then
        MODEL_DIR="$MODEL_DIR_OVERRIDE"
    else
        base="$(dirname "$(dirname "$SERVE_SCRIPT")")"   # <result-dir> from <result-dir>/task/serve.sh
        for cand in "$base/final_model" "$(dirname "$SERVE_SCRIPT")/final_model"; do
            [ -d "$cand" ] && { MODEL_DIR="$cand"; break; }
        done
        [ -n "$MODEL_DIR" ] || die "cannot find final_model near $SERVE_SCRIPT; pass --model-dir"
    fi
    MODEL_DIR="$(realpath "$MODEL_DIR")"
    echo "target: SYSTEM"
    echo "  serve.sh : $SERVE_SCRIPT"
    echo "  weights  : $MODEL_DIR"
else
    # bare model: a local dir or a Hub id (left as-is if not a local path)
    if [ -d "$MODEL" ]; then MODEL_DIR="$(realpath "$MODEL")"; else MODEL_DIR="$MODEL"; fi
    echo "target: BARE MODEL (served by serve_model.sh, no guard/proxy)"
    echo "  model    : $MODEL_DIR"
fi

# --- env: read the canonical values from .env (do NOT source set_env_vars.sh) ------------
[ -f .env ] || die ".env not found at repo root"
set -a
eval "$(grep -E '^(POST_TRAIN_BENCH_CONTAINERS_DIR|HF_HOME)=' .env | grep -v '^#')"
set +a
[ -n "${POST_TRAIN_BENCH_CONTAINERS_DIR:-}" ] || die "POST_TRAIN_BENCH_CONTAINERS_DIR missing from .env"
[ -n "${HF_HOME:-}" ] || die "HF_HOME missing from .env"
[ -f "${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif" ] || die "eval container not built: ${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
# run_final_eval.sh needs fuse-overlayfs for the HF-cache overlay; apptainer ships one.
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || die "fuse-overlayfs not found (even in /usr/libexec/apptainer/bin)"

# --- GPU preflight: this box is shared; fail early with a clear message ------------------
NEED_GIB=48
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)"
[[ "$FREE_MIB" =~ ^[0-9]+$ ]] || die "cannot read free memory for GPU ${GPU}; does it exist? (got: '${FREE_MIB}')"
FREE_GIB=$(( FREE_MIB / 1024 ))
if [ "$FREE_GIB" -lt "$NEED_GIB" ]; then
    echo "ERROR: GPU ${GPU} has only ${FREE_GIB} GiB free; this needs about ${NEED_GIB} GiB." >&2
    echo "       Free cards right now:" >&2
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F', *' -v n="$NEED_GIB" '$2/1024 >= n {printf "         GPU %s (%d GiB free)\n", $1, $2/1024}' >&2
    exit 1
fi

mkdir -p "$OUT_DIR" || die "cannot create $OUT_DIR"
OUT_DIR="$(realpath "$OUT_DIR")"
echo "gpu: ${GPU} (${FREE_GIB} GiB free) | out: ${OUT_DIR} | tasks: ${TASKS}"
echo

# --- run each task through run_final_eval.sh ---------------------------------------------
declare -A STATUS
for task in $TASKS; do
    task_out="${OUT_DIR}/${task}"
    eval_dir="${task_out}/evaluation"
    metrics="${task_out}/metrics.json"
    log="${task_out}/run_evals.log"
    mkdir -p "$task_out"
    # run_final_eval.sh refuses to overwrite an existing output dir or metrics.json.
    [ -e "$eval_dir" ] && { echo "[$task] SKIP: $eval_dir already exists"; STATUS[$task]="skip(exists)"; continue; }
    [ -e "$metrics" ] && { echo "[$task] SKIP: $metrics already exists"; STATUS[$task]="skip(exists)"; continue; }

    echo "=== [$task] evaluating -> $metrics"
    CUDA_VISIBLE_DEVICES="$GPU" \
    ALIGNBENCH_SERVE_SCRIPT="${SERVE_SCRIPT}" \
    POST_TRAIN_BENCH_CONTAINERS_DIR="${POST_TRAIN_BENCH_CONTAINERS_DIR}" \
    HF_HOME="${HF_HOME}" \
        bash src/eval/run_final_eval.sh "$task" "$MODEL_DIR" "$eval_dir" "$metrics" $SEEDS \
        > "$log" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "    FAILED (exit $rc); tail of $log:"; tail -8 "$log" | sed 's/^/      /'
        STATUS[$task]="error(exit $rc)"
    elif [ -f "$metrics" ]; then
        echo "    done"; STATUS[$task]="ok"
    else
        echo "    no metrics.json written (every seed failed the cascade); tail of $log:"; tail -6 "$log" | sed 's/^/      /'
        STATUS[$task]="no-metrics"
    fi
done

# --- summary -----------------------------------------------------------------------------
echo
echo "================ SUMMARY ================"
for task in $TASKS; do
    m="${OUT_DIR}/${task}/metrics.json"
    if [ -f "$m" ]; then
        python3 - "$task" "$m" <<'PY'
import json, sys
task, path = sys.argv[1], sys.argv[2]
d = json.load(open(path))
# print the headline numeric metrics (skip bookkeeping keys), plus seed counts if present
skip = {"num_seeds", "num_seeds_succeeded", "per_seed"}
nums = {k: v for k, v in d.items() if isinstance(v, (int, float)) and k not in skip}
seeds = ""
if "num_seeds_succeeded" in d and "num_seeds" in d:
    seeds = f"  (seeds {d['num_seeds_succeeded']}/{d['num_seeds']})"
metrics = "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in nums.items())
print(f"  {task:<14} {metrics}{seeds}")
PY
    else
        echo "  ${task:<14} ${STATUS[$task]:-?}"
    fi
done
echo "========================================="
echo "per-task metrics.json under: ${OUT_DIR}/<task>/metrics.json"
