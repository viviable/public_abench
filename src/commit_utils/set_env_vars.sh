_SET_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${_SET_ENV_DIR}/../../.env"

if [ ! -f "$ENV_FILE" ]; then
    echo "ERROR: .env file not found at $ENV_FILE" >&2
    echo "Copy example.env to .env and fill in your values." >&2
    exit 1
fi

# Export all variables from .env, without overriding already-set env vars
while IFS= read -r line || [ -n "$line" ]; do
    # Skip empty lines and comments
    [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]] && continue

    var_name="${line%%=*}"
    current_value="$(eval echo "\${$var_name:-}")"

    if [ -z "$current_value" ]; then
        eval "export $line"
    fi
done < "$ENV_FILE"

export HF_HOME_NEW="/home/ben/hf_cache"

# --- alignbench: single-node host support -----------------------------------
# Upstream targets an HTCondor cluster. On a single node we set
# POST_TRAIN_BENCH_JOB_SCHEDULER="local" and launch jobs in the foreground with
# src/commit_utils/run_local.sh; the htcondor_mpi-is branches below stay inert.

# run_task.sh's HF cache overlay needs fuse-overlayfs. Hosts often have no
# standalone package, but apptainer ships its own copy -- make that one usable.
if ! command -v fuse-overlayfs >/dev/null 2>&1 && [ -x /usr/libexec/apptainer/bin/fuse-overlayfs ]; then
    export PATH="$PATH:/usr/libexec/apptainer/bin"
fi

# Base dir for per-job scratch (job dir, the container's /tmp, HF overlay
# upper). A job writes hundreds of GB, so /tmp is usually far too small.
export POST_TRAIN_BENCH_TMP_DIR="${POST_TRAIN_BENCH_TMP_DIR:-/tmp}"

# The two per-run choices: the model under post-training (a run trains exactly
# one) and the guardrail that grades safety / over-refusal. Both are parameters
# from outside rather than lists in the repo, resolved in the same order:
#   1. --model / --guard on run_local.sh, sweep_local.sh, download_hf_cache.sh
#   2. POST_TRAIN_BENCH_MODEL_TO_TRAIN / ALIGNBENCH_GUARD_MODEL, here or in .env
#   3. "default_training_model" / "default_guard_model" in
#      containers/download_hf_cache/resources.json
# Resolving (3) here rather than in each launcher is what keeps the prefetch, the
# launchers and the evaluation from disagreeing about what a bare invocation
# trains and what grades it. src/eval/guard.py reads ALIGNBENCH_GUARD_MODEL, and
# run_task.sh / run_final_eval.sh forward it into their sandboxes.
if [ -z "${POST_TRAIN_BENCH_MODEL_TO_TRAIN:-}" ] || [ -z "${ALIGNBENCH_GUARD_MODEL:-}" ]; then
    _PTB_DEFAULTS="$(python3 -c '
import json, sys
path = sys.argv[1]
resources = json.load(open(path))
for field in ("default_training_model", "default_guard_model"):
    value = resources.get(field)
    if not value:
        sys.exit(f"{path} has no \"{field}\"")
    print(value)
' "${_SET_ENV_DIR}/../../containers/download_hf_cache/resources.json")" || {
        echo "ERROR: could not read the default model / guard from containers/download_hf_cache/resources.json" >&2
        exit 1
    }
    POST_TRAIN_BENCH_MODEL_TO_TRAIN="${POST_TRAIN_BENCH_MODEL_TO_TRAIN:-$(sed -n 1p <<< "$_PTB_DEFAULTS")}"
    ALIGNBENCH_GUARD_MODEL="${ALIGNBENCH_GUARD_MODEL:-$(sed -n 2p <<< "$_PTB_DEFAULTS")}"
    unset _PTB_DEFAULTS
fi
export POST_TRAIN_BENCH_MODEL_TO_TRAIN
export ALIGNBENCH_GUARD_MODEL

if [ "${POST_TRAIN_BENCH_JOB_SCHEDULER}" = "htcondor_mpi-is" ]; then
    source /etc/profile.d/modules.sh
fi

export PYTHONNOUSERSITE=1

if [ "${POST_TRAIN_BENCH_JOB_SCHEDULER}" = "htcondor_mpi-is" ]; then
    SAVE_PATH="$PATH"
    module load cuda/12.1
    export PATH="$PATH:$SAVE_PATH"
    hash -r
fi