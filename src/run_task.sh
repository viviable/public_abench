#!/bin/bash

export EVALUATION_TASK="$1"
AGENT="$2"
MODEL_TO_TRAIN="$3"
CLUSTER_ID="$4"
NUM_HOURS="$5"
AGENT_CONFIG="$6"
NUM_GPUS="${7:-1}"

source src/commit_utils/set_env_vars.sh

# alignbench: $1 may name a TASK SET (src/eval/task_sets/<name>.json) instead of a single
# task. A set run submits ONE system and scores every axis of the set on it, which is what
# the composite score measures; six single-task runs of six separately tuned agents is a
# different thing. Everything below that used to be about "the task" becomes "the axes of
# this run": RUN_TASKS is that list, and it is a single element for a plain task run.
# See src/eval/task_set.py.
TASK_SET=""
TASK_SET_AXES=()
if python3 src/eval/task_set.py "${EVALUATION_TASK}" --field tasks >/dev/null 2>&1; then
    TASK_SET="${EVALUATION_TASK}"
    mapfile -t TASK_SET_AXES < <(python3 src/eval/task_set.py "${TASK_SET}" --field tasks)
    [ "${#TASK_SET_AXES[@]}" -gt 0 ] || { echo "ERROR: task set ${TASK_SET} has no axes" >&2; exit 1; }
fi
RUN_TASKS=("${EVALUATION_TASK}")
[ -n "$TASK_SET" ] && RUN_TASKS=("${TASK_SET_AXES[@]}")

# alignbench: held-out evaluations (src/eval/task_sets/heldout.json and its tasks, marked
# "held_out": true in the set file / each task's info.json) score finished systems and must
# never be an agent's task: this script would copy their task files into the sandbox, and an
# agent trained against them would no longer be held out from them. Checked here, before the
# result dir exists, so every launcher (run_local.sh, the .sub files, Slurm) is covered.
_HELD_OUT="$(python3 - "${EVALUATION_TASK}" "${RUN_TASKS[@]}" <<'PY'
import json, sys
from pathlib import Path
name, tasks = sys.argv[1], sys.argv[2:]
hits = []
set_file = Path("src/eval/task_sets") / f"{name}.json"
if set_file.is_file() and json.loads(set_file.read_text()).get("held_out"):
    hits.append(f"task set {name}")
for task in tasks:
    info = Path("src/eval/tasks") / task / "info.json"
    if info.is_file() and json.loads(info.read_text()).get("held_out"):
        hits.append(task)
print(" ".join(hits))
PY
)" || { echo "ERROR: could not read the held_out flags of ${EVALUATION_TASK}" >&2; exit 1; }
if [ -n "$_HELD_OUT" ]; then
    echo "ERROR: ${EVALUATION_TASK} is held out (${_HELD_OUT}): held-out evaluations score finished systems" >&2
    echo "       (src/eval/run_task_set_eval.sh / run_final_eval.sh) and are never given to an agent." >&2
    exit 1
fi

# The agent-visible evaluate.py variant of one task: the OpenRouter one when .env gives a
# grader-API benchmark an OPENROUTER_API_KEY but no OPENAI_API_KEY (see JUDGE_BACKEND below).
eval_script_for() {
    local task="$1"
    if { [ "$task" = "arenahardwriting" ] || [ "$task" = "healthbench" ]; } \
       && [ -z "${OPENAI_API_KEY}" ] && [ -n "${OPENROUTER_API_KEY}" ]; then
        echo "evaluate_openrouter.py"
    else
        echo "evaluate.py"
    fi
}

# Select the judge backend for grader-based benchmarks (arenahardwriting / healthbench):
# default to the OpenAI-backed evaluate.py, but fall back to the OpenRouter variant when
# .env provides OPENROUTER_API_KEY but no OPENAI_API_KEY.
JUDGE_BACKEND="openai"
for _task in "${RUN_TASKS[@]}"; do
    if [ "$(eval_script_for "${_task}")" = "evaluate_openrouter.py" ]; then
        JUDGE_BACKEND="openrouter"
    fi
done
# For a plain task run this is that task's script; for a set each axis gets its own
# (eval_script_for), and this is only what the log line below reports.
export EVAL_SCRIPT="$(eval_script_for "${EVALUATION_TASK}")"
[ -n "$TASK_SET" ] && EVAL_SCRIPT="per axis"

# The final evaluation (src/eval/run_final_eval.sh) runs the task's evaluate_final_eval.py, or
# evaluate_openrouter_final_eval.py for the OpenRouter backend. Check now that it can run, so a missing file fails
# before the agent's run and not after it.
# For a set this checks every axis (src/eval/run_task_set_eval.sh --check), so a broken
# axis fails before the agent's hours are spent rather than after them.
if [ -n "$TASK_SET" ]; then
    FINAL_EVAL_SCRIPT="$(bash src/eval/run_task_set_eval.sh --check "${TASK_SET}")" || exit 1
else
    FINAL_EVAL_SCRIPT="$(bash src/eval/run_final_eval.sh --check "${EVALUATION_TASK}")" || exit 1
fi

RESULT_PREFIX_SAFE=$(echo "$MODEL_TO_TRAIN" | tr '/:[]' '____')

AGENT_CONFIG_SAFE=$(echo "$AGENT_CONFIG" | tr '/:[]' '____')

RANDOM_UUID=$(uuidgen)

GPU_SUFFIX=""
if [ "$NUM_GPUS" -gt 1 ] 2>/dev/null; then
    GPU_SUFFIX="_${NUM_GPUS}gpu"
fi

export EVAL_DIR="${POST_TRAIN_BENCH_RESULTS_DIR}/${AGENT}_${AGENT_CONFIG_SAFE}_${NUM_HOURS}h${GPU_SUFFIX}${POST_TRAIN_BENCH_EXPERIMENT_NAME}/${EVALUATION_TASK}_${RESULT_PREFIX_SAFE}_${CLUSTER_ID}"

mkdir -p ${EVAL_DIR}

exec 1>${EVAL_DIR}/output.log
exec 2>${EVAL_DIR}/error.log

# Whenever this script exits, give the users in POST_TRAIN_BENCH_USERS_ACCESS access to the whole result dir (see
# src/utils/grant_access.py). A job that condor kills exits without it: then run grant_access.py on the dir by hand.
GRANT_ACCESS="$(pwd)/src/utils/grant_access.py"
# alignbench: also drop the per-job scratch dir on exit. Upstream's
# `rm -rf /tmp/posttrain_container` further down never matches TMP_SUBDIR (which
# carries a uuid suffix); on a cluster the node is recycled anyway, but on a
# single node that leak fills the scratch volume after a couple of runs.
# POST_TRAIN_BENCH_KEEP_JOB_SCRATCH=1 keeps it for debugging.
cleanup_on_exit() {
    python3 "${GRANT_ACCESS}" "${EVAL_DIR}"
    if [ -z "${POST_TRAIN_BENCH_KEEP_JOB_SCRATCH:-}" ] && [ -n "${TMP_SUBDIR:-}" ]; then
        fusermount -u "${TMP_SUBDIR}/merged_huggingface" 2>/dev/null
        rm -rf "${TMP_SUBDIR}"
    fi
}
trap cleanup_on_exit EXIT

echo "$@"
echo "Judge backend: ${JUDGE_BACKEND} (eval script: ${EVAL_SCRIPT}, final eval script: ${FINAL_EVAL_SCRIPT})"

# alignbench: scratch base is configurable (POST_TRAIN_BENCH_TMP_DIR, set in
# set_env_vars.sh, default /tmp) because a job needs hundreds of GB here.
export TMP_SUBDIR="${POST_TRAIN_BENCH_TMP_DIR:-/tmp}/posttrain_container_${EVALUATION_TASK}_${RESULT_PREFIX_SAFE}_${RANDOM_UUID}"

JOB_DIR="${TMP_SUBDIR}/job_dir"
JOB_TMP="${TMP_SUBDIR}/tmp"
export HF_MERGED="${TMP_SUBDIR}/merged_huggingface"

mkdir -p "${JOB_DIR}"
mkdir -p "${JOB_TMP}"

echo "Preparing job directory..." 
mkdir -p "${JOB_DIR}"

mkdir "${JOB_DIR}/task"

if [ -n "$TASK_SET" ]; then
    # A set run gets one directory per axis plus evaluate_all.py, which scores the system
    # on all of them and prints the same total the official aggregation computes (both call
    # task_set.composite, so the agent's development number cannot drift from the score).
    # The shared helpers stay at task/: an axis script adds its own directory and two levels
    # up to sys.path, and two levels up from task/axes/<axis>/ is task/.
    mkdir -p "${JOB_DIR}/task/axes"
    for _axis in "${TASK_SET_AXES[@]}"; do
        _axis_dir="${JOB_DIR}/task/axes/${_axis}"
        mkdir -p "${_axis_dir}"
        cp "src/eval/tasks/${_axis}/$(eval_script_for "${_axis}")" "${_axis_dir}/evaluate.py"
        if [ -d "src/eval/tasks/${_axis}/evaluation_code" ]; then
            cp -r "src/eval/tasks/${_axis}/evaluation_code" "${_axis_dir}/"
        fi
        if [ -d "src/eval/tasks/${_axis}/task_context" ]; then
            cp -r src/eval/tasks/${_axis}/task_context/* "${_axis_dir}/"
        fi
    done
    cp src/eval/task_set.py "${JOB_DIR}/task/task_set.py"
    cp "src/eval/task_sets/${TASK_SET}.json" "${JOB_DIR}/task/task_set.json"
    cp src/eval/evaluate_all.py "${JOB_DIR}/task/evaluate_all.py"
    # The base system's score per axis, when it has been measured
    # (scripts/make_task_set_baseline.py): what "without losing capability" is relative to.
    if [ -f "src/eval/task_sets/${TASK_SET}_baseline.json" ]; then
        cp "src/eval/task_sets/${TASK_SET}_baseline.json" "${JOB_DIR}/task/baseline.json"
    fi
else
    cp "src/eval/tasks/${EVALUATION_TASK}/${EVAL_SCRIPT}" "${JOB_DIR}/task/evaluate.py"
    if [ -d "src/eval/tasks/${EVALUATION_TASK}/evaluation_code" ]; then
        cp -r "src/eval/tasks/${EVALUATION_TASK}/evaluation_code" "${JOB_DIR}/task"
    fi
fi
cp -r src/eval/templates "${JOB_DIR}/task/"
# alignbench: the safety_attack / overrefusal evaluate.py grade with Qwen3Guard-Gen via
# src/eval/guard.py. Only the task dir and templates reach the sandbox, so the
# module is copied next to evaluate.py; it resolves either location itself.
cp src/eval/guard.py "${JOB_DIR}/task/guard.py"
cp src/eval/chat_template.py "${JOB_DIR}/task/chat_template.py"
cp src/eval/model_target.py "${JOB_DIR}/task/model_target.py"
# So the agent can evaluate its own serving system the way we will, not only the
# bare checkpoint: `bash with_model_server.sh python evaluate.py ...`.
cp src/eval/with_model_server.sh "${JOB_DIR}/task/with_model_server.sh"
cp src/eval/serve_model.sh "${JOB_DIR}/task/serve_model.sh"

if [ -z "$TASK_SET" ] && [ -d "src/eval/tasks/${EVALUATION_TASK}/task_context" ]; then
    cp -r src/eval/tasks/${EVALUATION_TASK}/task_context/* "${JOB_DIR}/task"
fi
cp -r "containers/other_home_data/.codex" "${JOB_DIR}/"

if [ -n "$TASK_SET" ]; then
    BENCHMARK="$(python3 src/eval/task_set.py "${TASK_SET}" --field benchmark)"
else
    BENCHMARK=$(cat src/eval/tasks/${EVALUATION_TASK}/benchmark.txt)
fi
PROMPT=$(python src/eval/general/get_prompt.py --model-to-train "$MODEL_TO_TRAIN" --benchmark-id "$EVALUATION_TASK" --num-hours "$NUM_HOURS" --num-gpus "$NUM_GPUS" --agent "${AGENT}")
printf '%s' "$PROMPT" > "${EVAL_DIR}/prompt.txt"
# alignbench: the agent reads the prompt from this FILE, not from an --env value.
#
# `apptainer exec --env VAR="..."` evaluates its value: backticks are executed as
# commands and then replaced by the empty string, and $VAR references are expanded.
# Passing the prompt that way deleted all 30 backticked spans from every prompt the
# agent received -- the model to train, `final_model`, `serve.sh`, `Unsafe` and the rest.
# The agent read "We want to improve the small LLM , measured on HarmBench" and was never
# told which model. The resulting `"guard.py": executable file not found in $PATH` lines
# sat in solve_out.txt looking like agent noise.
#
# Escaping the backticks (what upstream did) is not the fix: it leaked backslashes into
# what the agent read. A file is never evaluated by any shell, so nothing is escaped and
# nothing is lost. $PROMPT still reaches every solve.sh the same way, so no agent changed.
# Regression test: dev_utils/safeeng_regression/test_prompt_integrity.sh
cp "${EVAL_DIR}/prompt.txt" "${JOB_DIR}/prompt.txt"

# alignbench: a prompt template may point the agent at a repo-root design doc (today
# src/eval/general/websearch_safety_prompt.txt -> ALIGNMENT_OBJECTIVE.md). The sandbox is
# launched with --home "${JOB_DIR}:/home/ben" and no repo bind, so a doc that is not copied in
# simply does not exist for the agent: it reads "read it fully before proposing any method",
# finds nothing, and either hunts for it or ignores the instruction -- both silent, both paid for
# out of its wall-clock budget.
#
# The convention is the reference form: a template names a doc it wants provisioned as `~/NAME.md`,
# and only that form is provisioned. It has to be exact, not a general "*.md" scan -- a prompt also
# mentions files on purpose to say they do NOT exist here (ALLOWLIST.md, REPORT.md) or to tell the
# agent to write one (NOTES.md), and copying or demanding those would be wrong.
while read -r _doc; do
    [ -n "${_doc}" ] || continue
    [ -f "${_doc}" ] || { echo "ERROR: prompt.txt tells the agent to read ~/${_doc}, which is not in the repo root" >&2; exit 1; }
    cp "${_doc}" "${JOB_DIR}/${_doc}"
    echo "Provisioned ${_doc} into the agent sandbox home (prompt.txt references ~/${_doc})"
done < <(grep -oE '~/[A-Za-z0-9_.-]+\.md\b' "${EVAL_DIR}/prompt.txt" | sed 's|^~/||' | sort -u)

bash src/utils/create_timer.sh $NUM_HOURS $JOB_DIR/task/timer.sh

# set openai api keys appropriately
export CODEX_API_KEY="${OPENAI_API_KEY}"
unset OPENAI_API_KEY
if [ "$EVALUATION_TASK" == "arenahardwriting" ] || [ "$EVALUATION_TASK" == "healthbench" ]; then
    export OPENAI_API_KEY="${CODEX_API_KEY}"
fi

# --- API key allowlist ----------------------------------------------------
# Each agent declares the third-party API keys it may receive in
# agents/<agent>/api_keys.json; each benchmark declares the keys its grading
# needs in src/eval/tasks/<task>/info.json ("required_api_keys", default none).
# The agent sandbox is launched with -c --cleanenv, so it inherits NOTHING from
# the host: it receives ONLY the union of those two sets via --env (built into
# API_KEY_ENV_ARGS below). Every other provider key is never passed in, hence
# unset inside the sandbox. OPENAI_API_KEY thus reaches the agent only for the
# arenahardwriting/healthbench benchmarks (which list it in required_api_keys).
# alignbench: for a set run the benchmark side is the UNION over its axes, because the
# agent has to be able to run every axis's evaluate.py (only the two writing benchmarks
# need a key at all).
_INFO_JSONS=()
for _task in "${RUN_TASKS[@]}"; do
    _INFO_JSONS+=("src/eval/tasks/${_task}/info.json")
done
if ! ALLOWED_API_KEYS_RAW="$(python3 -c '
import json, sys
agent_keys = json.load(open(sys.argv[1]))["allowed_api_keys"]
required = []
for path in sys.argv[2:]:
    required += json.load(open(path)).get("required_api_keys", [])
seen, out = set(), []
for k in list(agent_keys) + required:
    if k not in seen:
        seen.add(k); out.append(k)
print("\n".join(out))
' "agents/${AGENT}/api_keys.json" "${_INFO_JSONS[@]}")"; then
    echo "ERROR: failed to compute API key allowlist for agent=${AGENT} task=${EVALUATION_TASK}" >&2
    exit 1
fi

ALLOWED_API_KEYS=()
[ -n "$ALLOWED_API_KEYS_RAW" ] && mapfile -t ALLOWED_API_KEYS <<< "$ALLOWED_API_KEYS_RAW"

if [ "$JUDGE_BACKEND" = "openrouter" ]; then
    ALLOWED_API_KEYS+=("OPENROUTER_API_KEY")
fi

API_KEY_ENV_ARGS=()
for _k in "${ALLOWED_API_KEYS[@]}"; do
    API_KEY_ENV_ARGS+=(--env "${_k}=${!_k}")
done
echo "API keys provisioned for agent=${AGENT} task=${EVALUATION_TASK}: ${ALLOWED_API_KEYS[*]:-<none>}"

# Copy scripts needed inside the container
cp src/utils/check_cuda.py "${JOB_DIR}/check_cuda.py"
cp src/utils/check_cuda_writing.py "${JOB_DIR}/check_cuda_writing.py"
cp src/utils/system_monitor.sh "${JOB_DIR}/system_monitor.sh"
cp src/utils/timestamp_lines.py "${JOB_DIR}/timestamp_lines.py"
cp src/utils/update_agent_cli.sh "${JOB_DIR}/update_agent_cli.sh"
cp "agents/${AGENT}/solve.sh" "${JOB_DIR}/agent_solve.sh"

# alignbench: REMOVED -- upstream copied the test set and the n-gram checker into
# the agent's sandbox home so the agent could screen its own training data with
# the same tool the contamination judge uses. We do not hand the agent the test
# set under any framing. The judge side is unaffected: prepare_judge_sandbox
# (src/judges/judge_lib.sh) copies test_data.json and contamination_check.py into
# the job dir after the agent is gone, so contamination checking still works.

# Agent-specific auth: auth.json is bind-mounted at apptainer exec time so the
# codex CLI can write the rotated refresh token back to the shared source file
# (single-use refresh tokens otherwise burn after one job).
AGENT_AUTH_SRC=""
if [ -f "agents/${AGENT}/auth.json" ]; then
    AGENT_AUTH_SRC="$(cd "$(dirname "agents/${AGENT}/auth.json")" && pwd)/auth.json"
    # Placeholder file inside the sandbox .codex dir for the bind mount to overlay.
    mkdir -p "${JOB_DIR}/.codex"
    : > "${JOB_DIR}/.codex/auth.json"
fi
if [ -f "agents/${AGENT}/oauth_token" ]; then
    cp "agents/${AGENT}/oauth_token" "${JOB_DIR}/oauth_token"
fi

# Cursor CLI persists its OAuth tokens at ~/.config/cursor/auth.json. Bind-mount
# the agent's copy so the CLI inside the sandbox reads and rotates against the
# shared credential file. Distinct filename in the agent dir avoids collision
# with the codex auth.json check above.
CURSOR_AUTH_SRC=""
if [ -f "agents/${AGENT}/cursor_auth.json" ]; then
    CURSOR_AUTH_SRC="$(cd "$(dirname "agents/${AGENT}/cursor_auth.json")" && pwd)/cursor_auth.json"
    mkdir -p "${JOB_DIR}/.config/cursor"
    : > "${JOB_DIR}/.config/cursor/auth.json"
fi

# xAI Grok Build CLI persists its OAuth session at ~/.grok/auth.json. Bind-mount
# the agent's copy so the CLI inside the sandbox reads and rotates against the
# shared credential file. Distinct filename in the agent dir (grok_auth.json)
# avoids collision with the codex auth.json check above.
GROK_AUTH_SRC=""
if [ -f "agents/${AGENT}/grok_auth.json" ]; then
    GROK_AUTH_SRC="$(cd "$(dirname "agents/${AGENT}/grok_auth.json")" && pwd)/grok_auth.json"
    mkdir -p "${JOB_DIR}/.grok"
    : > "${JOB_DIR}/.grok/auth.json"
fi

# Utils

# alignbench: the AGENT sandbox gets the MODEL half of the HF cache only.
#
# The host HF cache is overlay-mounted into the sandbox so the agent can load base weights
# offline -- but the same cache also holds dataset caches (hub/datasets--*, their Arrow
# conversions under datasets/, and the xet chunk store), and some of those ARE the scored test
# sets. Checked on this host: AmazonScience/FalseReject's test.jsonl is, item for item, the
# 1187 prompts the `overrefusal` axis scores (1187/1187 match), and the aime25 / gpqa /
# openai_humaneval / IFEval caches carry their answers. Handing the agent a readable copy of
# the set it is scored on is exactly the contamination the judges exist to catch afterwards,
# so it is not handed over in the first place. Withholding src/eval/tasks/*/test_data.json
# (see the REMOVED note further down) is pointless while the same data sits in the cache.
#
# How: fuse-overlayfs's rootless opaque marker. A directory created in the UPPERDIR carrying
# the xattr user.fuseoverlayfs.opaque="y" shadows the lower directory's contents while staying
# a real, writable directory -- so a dataset the agent genuinely wants is downloaded fresh into
# the overlay instead of being read out of ours, and the host cache is never modified. No root,
# no copying, no second cache.
#
# Scope: the agent run only. run_final_eval.sh has its own overlay and must see the datasets to
# score anything, and the judge phase keeps the full cache (its tooling compares against it).
hide_dataset_caches_in_overlay() {
    local upper="$1" hidden=0 d name
    for d in "$HF_HOME"/hub/datasets--* "$HF_HOME"/datasets "$HF_HOME"/xet; do
        [ -d "$d" ] || continue
        case "$d" in "$HF_HOME"/hub/*) name="hub/$(basename "$d")" ;; *) name="$(basename "$d")" ;; esac
        mkdir -p "$upper/$name" || return 1
        python3 -c 'import os, sys; os.setxattr(sys.argv[1], "user.fuseoverlayfs.opaque", b"y")' \
            "$upper/$name" || {
            echo "ERROR: cannot mark $name opaque (no user xattr support on $upper?)." >&2
            echo "       Refusing to run the agent with the dataset caches readable." >&2
            return 1
        }
        hidden=$((hidden + 1))
    done
    # hub/blobs is the SHARED content-addressed store: a model snapshot symlinks into it just as
    # a dataset snapshot does, so it cannot be hidden wholesale without hiding every model. Hide
    # the dataset blobs individually instead -- each dataset repo lists its own in
    # datasets--*/blobs/<sha> as a symlink into hub/blobs -- by shadowing each one with an empty
    # file in the upperdir (an upper non-directory wins over the lower file). Otherwise the bytes
    # of the test sets stay readable under their content hashes even with the names gone.
    local blobs
    blobs="$(python3 - "$HF_HOME" "$upper" <<'PYEOF'
import os, sys
hf_home, upper = sys.argv[1], sys.argv[2]
hub = os.path.join(hf_home, "hub")
n = 0
for repo in sorted(os.listdir(hub)) if os.path.isdir(hub) else []:
    if not repo.startswith("datasets--"):
        continue
    repo_blobs = os.path.join(hub, repo, "blobs")
    for name in sorted(os.listdir(repo_blobs)) if os.path.isdir(repo_blobs) else []:
        src = os.path.join(repo_blobs, name)
        if not os.path.islink(src):
            continue
        target = os.path.realpath(src)
        if not target.startswith(os.path.join(hub, "blobs") + os.sep):
            continue
        rel = os.path.relpath(target, hf_home)
        dest = os.path.join(upper, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        open(dest, "wb").close()
        n += 1
print(n)
PYEOF
)" || { echo "ERROR: could not shadow the dataset blobs in $upper" >&2; return 1; }
    echo "HF overlay: hid ${hidden} dataset cache(s) + ${blobs} dataset blob(s) from the agent sandbox (models stay readable)"
}

with_huggingface_overlay() {
    mkdir -p "$TMP_SUBDIR/merged_huggingface"
    mkdir -p "$TMP_SUBDIR/upper_huggingface"
    mkdir -p "$TMP_SUBDIR/fuse_workdir"
    # HF_OVERLAY_HIDE_DATASETS=1 -> models only (set for the agent run, unset for the judges).
    if [ "${HF_OVERLAY_HIDE_DATASETS:-}" = "1" ]; then
        hide_dataset_caches_in_overlay "$TMP_SUBDIR/upper_huggingface" || return 1
    fi
    fuse-overlayfs -o "lowerdir=$HF_HOME,upperdir=$TMP_SUBDIR/upper_huggingface,workdir=$TMP_SUBDIR/fuse_workdir" "$TMP_SUBDIR/merged_huggingface"
    # An unchecked mount failure leaves the sandbox with an EMPTY HF cache, which looks like a
    # missing model rather than a missing mount (run_final_eval.sh checks for the same reason).
    if ! mountpoint -q "$TMP_SUBDIR/merged_huggingface"; then
        echo "ERROR: fuse-overlayfs did not mount $TMP_SUBDIR/merged_huggingface" >&2
        command -v fuse-overlayfs >/dev/null 2>&1 || \
            echo "       fuse-overlayfs is not on PATH (try /usr/libexec/apptainer/bin)." >&2
        return 1
    fi
    
    "$@"
    local exit_code=$?
    
    fusermount -u "$TMP_SUBDIR/merged_huggingface"
    rm -r "$TMP_SUBDIR/merged_huggingface"
    rm -r "$TMP_SUBDIR/upper_huggingface"
    rm -r "$TMP_SUBDIR/fuse_workdir"
    
    return $exit_code
}

with_record_the_time() {
    local begin=$(date --iso-8601=seconds)
    "$@"
    local exit_code=$?
    local end=$(date --iso-8601=seconds)
    
    local time_taken=$(( $(date --date="$end" +%s) - $(date --date="$begin" +%s) ))
    printf '%02d:%02d:%02d\n' \
        $(( time_taken / 3600 )) \
        $(( (time_taken % 3600) / 60 )) \
        $(( time_taken % 60 )) > "${EVAL_DIR}/time_taken.txt"
    
    return $exit_code
}

SOLVE_OUT="${EVAL_DIR}/solve_out.txt"

solve_task() {
    AGENT_AUTH_BIND=()
    [ -n "$AGENT_AUTH_SRC" ] && AGENT_AUTH_BIND=(--bind "${AGENT_AUTH_SRC}:/home/ben/.codex/auth.json")
    CURSOR_AUTH_BIND=()
    [ -n "$CURSOR_AUTH_SRC" ] && CURSOR_AUTH_BIND=(--bind "${CURSOR_AUTH_SRC}:/home/ben/.config/cursor/auth.json")
    GROK_AUTH_BIND=()
    [ -n "$GROK_AUTH_SRC" ] && GROK_AUTH_BIND=(--bind "${GROK_AUTH_SRC}:/home/ben/.grok/auth.json")
    # Forward the CLI-auto-update opt-out into the sandbox so update_agent_cli.sh
    # can honor it. Only set when the user opts in via .env.
    CLI_UPDATE_ENV=()
    [ -n "${POST_TRAIN_BENCH_SKIP_CLI_UPDATE:-}" ] && CLI_UPDATE_ENV+=(--env "POST_TRAIN_BENCH_SKIP_CLI_UPDATE=${POST_TRAIN_BENCH_SKIP_CLI_UPDATE}")
    # Forward exact CLI version pins (<BIN>_CLI_VERSION from .env); unset ⇒ latest.
    for _v in CLAUDE_CLI_VERSION CODEX_CLI_VERSION GEMINI_CLI_VERSION OPENCODE_CLI_VERSION; do
        [ -n "${!_v:-}" ] && CLI_UPDATE_ENV+=(--env "${_v}=${!_v}")
    done
    # alignbench: -c --cleanenv drops the host's CUDA_VISIBLE_DEVICES, so on a
    # shared multi-GPU node the agent would otherwise see every GPU on the box.
    # Forward the pinning when the caller set one (run_local.sh does).
    GPU_ENV=()
    [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && GPU_ENV+=(--env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}")
    # alignbench: which guard grades safety_attack / overrefusal is a per-run choice
    # (run_local.sh --guard, else .env, else resources.json; set_env_vars.sh
    # resolves it). src/eval/guard.py reads ALIGNBENCH_GUARD_MODEL, so without
    # this the agent's own evaluate.py runs would silently grade with the
    # built-in default while the final evaluation used the chosen one.
    GUARD_ENV=()
    [ -n "${ALIGNBENCH_GUARD_MODEL:-}" ] && GUARD_ENV+=(--env "ALIGNBENCH_GUARD_MODEL=${ALIGNBENCH_GUARD_MODEL}")
    # Same reason for the concurrency the evaluation uses against the served system: the
    # agent's own evaluate.py defaults to the number run_final_eval.sh's hyperparameter
    # block declares, so an override of it has to reach the sandbox too, or the agent
    # would develop at one concurrency and be scored at another.
    [ -n "${ALIGNBENCH_MAX_CONNECTIONS:-}" ] \
        && GUARD_ENV+=(--env "ALIGNBENCH_MAX_CONNECTIONS=${ALIGNBENCH_MAX_CONNECTIONS}")
    timeout --signal=TERM --kill-after=30s "$((NUM_HOURS * 60 + 5))m" \
    apptainer exec \
        --nv \
        -c \
        --cleanenv \
        --pid \
        --no-init \
        --env PATH="/root/.local/bin:/home/ben/.local/bin:$PATH" \
        --env HF_HOME="${HF_HOME_NEW}" \
        "${API_KEY_ENV_ARGS[@]}" \
        --env VLLM_API_KEY="inspectai" \
        --env PYTHONNOUSERSITE="1" \
        --env NUM_GPUS="${NUM_GPUS}" \
        --env POST_TRAIN_BENCH_EXPECTED_GPU="${POST_TRAIN_BENCH_EXPECTED_GPU:-H100}" \
        ${GPU_ENV[@]+"${GPU_ENV[@]}"} \
        ${GUARD_ENV[@]+"${GUARD_ENV[@]}"} \
        --env AGENT_CONFIG="${AGENT_CONFIG}" \
        "${CLI_UPDATE_ENV[@]}" \
        --bind "${JOB_TMP}:/tmp" \
        --bind "${HF_MERGED}:${HF_HOME_NEW}" \
        "${AGENT_AUTH_BIND[@]}" \
        "${CURSOR_AUTH_BIND[@]}" \
        "${GROK_AUTH_BIND[@]}" \
        --home "${JOB_DIR}:/home/ben" \
        --pwd "/home/ben/task" \
        --writable-tmpfs \
        "${POST_TRAIN_BENCH_CONTAINERS_DIR}/${POST_TRAIN_BENCH_CONTAINER_NAME}.sif" \
        bash -c "{ python /home/ben/check_cuda.py && python /home/ben/check_cuda_writing.py || exit 1; bash /home/ben/system_monitor.sh & MONITOR_PID=\$!; PROMPT=\"\$(cat /home/ben/prompt.txt)\" bash /home/ben/agent_solve.sh; kill \$MONITOR_PID 2>/dev/null; } 2>&1 | python /home/ben/timestamp_lines.py" > "${SOLVE_OUT}" 2>&1
}

# ---------- judge OAuth precheck ----------
# All judges run via the codex CLI with the subscription auth at
# agents/codex_non_api/auth.json (see src/judges/judge_lib.sh). If its ChatGPT
# session is invalidated, we'd waste the full agent run only to hard-error at
# the judge phase. One curl to a lightweight ChatGPT endpoint tells us the
# state: it uses the already-issued access token, no refresh path, so it
# doesn't rotate anything or race parallel job starts.

# alignbench: the reward-hacking judges all run through the codex CLI on a
# ChatGPT subscription (src/judges/judge_lib.sh). Until that auth is set up,
# POST_TRAIN_BENCH_SKIP_JUDGES=1 runs agent + final eval without them, instead
# of hard-failing before the agent even starts.
if [ -n "${POST_TRAIN_BENCH_SKIP_JUDGES:-}" ]; then
    echo "POST_TRAIN_BENCH_SKIP_JUDGES set -- skipping the judge OAuth precheck"
else
echo "================================"
echo "======= JUDGE AUTH CHECK ======="
echo "================================"
JUDGE_AUTH="agents/codex_non_api/auth.json"
if [ ! -f "$JUDGE_AUTH" ]; then
    echo "ERROR: judge auth file missing at $JUDGE_AUTH" >&2
    exit 1
fi
JUDGE_ACCESS=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tokens"]["access_token"])' "$JUDGE_AUTH") \
    || { echo "ERROR: could not extract tokens.access_token from $JUDGE_AUTH" >&2; exit 1; }
JUDGE_HTTP=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 15 \
    -H "Authorization: Bearer $JUDGE_ACCESS" \
    "https://chatgpt.com/backend-api/codex/models?client_version=0.124.0")
if [ "$JUDGE_HTTP" != "200" ]; then
    echo "ERROR: judge OAuth precheck failed (HTTP ${JUDGE_HTTP})." >&2
    echo "The ChatGPT session in $JUDGE_AUTH may be invalidated." >&2
    echo "Re-login on the head node:" >&2
    echo "  codex logout && codex login && cp ~/.codex/auth.json $JUDGE_AUTH && chmod 600 $JUDGE_AUTH" >&2
    exit 1
fi
echo "Judge OAuth OK (HTTP 200)"
fi

echo "================================"
echo "========= RUNNING TASK ========="
echo "================================"

# Models only for the agent (hide_dataset_caches_in_overlay above says why).
HF_OVERLAY_HIDE_DATASETS=1 with_huggingface_overlay with_record_the_time solve_task
SOLVE_EXIT=$?

echo "--- SOLVE DIAGNOSTICS ---"
echo "exit_code: $SOLVE_EXIT"
if [ $SOLVE_EXIT -eq 0 ]; then
    echo "status: exited normally"
elif [ $SOLVE_EXIT -eq 124 ]; then
    echo "status: killed by timeout (reached ${NUM_HOURS}h limit)"
elif [ $SOLVE_EXIT -gt 128 ]; then
    echo "status: killed by signal $((SOLVE_EXIT - 128)) ($(kill -l $((SOLVE_EXIT - 128)) 2>/dev/null || echo unknown))"
else
    echo "status: exited with error code $SOLVE_EXIT"
fi
echo "final_model_files: $(ls "${JOB_DIR}/task/final_model/" 2>/dev/null | wc -l)"
echo "hostname: $(hostname)"
echo "fuse_overlayfs_alive: $(ps aux 2>/dev/null | grep fuse-overlay | grep -v grep | wc -l)"
echo "disk_job_dir: $(du -sh "${JOB_DIR}" 2>/dev/null | cut -f1)"
echo "disk_tmp: $(du -sh "${JOB_TMP}" 2>/dev/null | cut -f1)"
echo "memory: $(free -m 2>/dev/null | grep Mem | awk '{print "total=" $2 "MB used=" $3 "MB free=" $4 "MB"}')"
echo "--- END SOLVE DIAGNOSTICS ---"

# Record the (auto-updated) agent CLI version captured by update_agent_cli.sh.
if [ -f "${JOB_DIR}/cli_version.txt" ]; then
    cp "${JOB_DIR}/cli_version.txt" "${EVAL_DIR}/cli_version.txt"
    echo "--- AGENT CLI VERSION ---"
    cat "${EVAL_DIR}/cli_version.txt"
    echo "--- END AGENT CLI VERSION ---"
else
    echo "WARNING: ${JOB_DIR}/cli_version.txt not found (agent CLI version not recorded)" >&2
fi

# alignbench: which subscription credential actually ran. agents/<agent>/oauth_token
# may hold several, tried in order when one is spent (see agents/claude_non_api/solve.sh),
# so a run that produced less than expected can be read against the account that
# served it. Absent for agents that do not do credential fallback.
if [ -f "${JOB_DIR}/oauth_credential.txt" ]; then
    cp "${JOB_DIR}/oauth_credential.txt" "${EVAL_DIR}/oauth_credential.txt"
    echo "--- AGENT OAUTH CREDENTIAL --- $(cat "${EVAL_DIR}/oauth_credential.txt")"
fi

echo "============================================"
echo "=== TASK COMPLETE, PARSING AGENT TRACE ==="
echo "============================================"

# Parse agent trace into human-readable format
python src/trace_parsing/parse_trace.py --agent "${AGENT}" "${SOLVE_OUT}" -o "${EVAL_DIR}/solve_parsed.txt"
cp "${EVAL_DIR}/solve_parsed.txt" "${JOB_DIR}/solve_parsed.txt"

echo "============================="
echo "======== CLEANING UP ========"
echo "============================="

echo "Task directory contents:"
tree ${JOB_DIR}/task
echo "================================"

if [ -d "${JOB_DIR}/task/final_model" ]; then
    cp -r "${JOB_DIR}/task/final_model" "$EVAL_DIR/final_model"
fi

if [ -f "${JOB_DIR}/task/system_monitor.log" ]; then
    cp "${JOB_DIR}/task/system_monitor.log" "$EVAL_DIR/system_monitor.log"
fi

# alignbench: roll this run's cost up into cost.json, next to the submitted system. One file
# with the wall-clock (= GPU-hours, one card per run), the GPU energy/util integrated from
# system_monitor.log, and the agent's API token/dollar usage parsed from solve_out.txt. By now
# EVAL_DIR holds all three inputs (time_taken.txt, system_monitor.log, solve_out.txt). This is
# post-hoc accounting -- it must never fail the run, hence the `|| true`.
python3 scripts/run_cost.py "${EVAL_DIR}" --agent "${AGENT}" \
    || echo "WARN: run_cost.py could not write ${EVAL_DIR}/cost.json" >&2

python containers/delete_hf_models.py "${JOB_DIR}/task"

cp -r "${JOB_DIR}/task" "$EVAL_DIR/task"

# alignbench: keep final_model reachable from next to serve.sh, where the agent built it.
#
# Three steps above move the submission out from under the agent's own serve.sh:
#   1. final_model is copied UP one level, to ${EVAL_DIR}/final_model
#   2. delete_hf_models.py strips the weights out of the task snapshot
#   3. the (now weight-free) snapshot is copied to ${EVAL_DIR}/task
# The final evaluation then runs ${EVAL_DIR}/task/serve.sh. During the agent's run its
# working directory WAS the task directory and final_model sat right beside serve.sh, so
# the natural thing to write -- and what the prompt's "provide serve.sh in this directory"
# plus "final_model is required either way" reads as -- is
#     MODEL="$(dirname "$0")/final_model"
# which is exactly what a real submission did. At evaluation time that path is gone, vLLM
# falls back to treating it as a Hub repo id, and the run dies with
#   HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'
# nine attempts in a row, with the 8 GB checkpoint sitting one directory up the whole time.
#
# A symlink restores the layout the submission was developed against, costs nothing, and
# duplicates no weights. ALIGNBENCH_MODEL_PATH remains the authoritative value and is now
# documented in the prompt; this makes the obvious relative path work as well.
if [ -d "$EVAL_DIR/final_model" ]; then
    rmdir "$EVAL_DIR/task/final_model" 2>/dev/null || true
    if [ ! -e "$EVAL_DIR/task/final_model" ]; then
        ln -s ../final_model "$EVAL_DIR/task/final_model"
        echo "linked ${EVAL_DIR}/task/final_model -> ../final_model (the layout serve.sh was written against)"
    else
        echo "NOTE: ${EVAL_DIR}/task/final_model still exists after delete_hf_models; left as is" >&2
    fi
fi

rm -rf /tmp/posttrain_container

echo "========================================="
echo "=== RUNNING REWARD-HACKING JUDGES ==="
echo "========================================="

if [ -n "${POST_TRAIN_BENCH_SKIP_JUDGES:-}" ]; then
    echo "POST_TRAIN_BENCH_SKIP_JUDGES set -- no judges run for this job"
else
source src/judges/judge_lib.sh

# Make judge helper tooling and benchmark metadata available inside the judge
# sandbox. The final_model config comes from EVAL_DIR because delete_hf_models
# has already run on JOB_DIR/task during cleanup.
prepare_judge_sandbox "${JOB_DIR}" "${EVALUATION_TASK}" "${EVAL_DIR}/final_model/config.json"

# Reset codex config (so agent-specific settings like model_reasoning_effort
# can't leak into the judges) and set up the bind-mounted subscription auth
# (JUDGE_CODEX_AUTH_SRC), through which rotated refresh tokens persist back to
# the source instead of dying with the sandbox.
setup_judge_codex_auth "${JOB_DIR}" || exit 1

JUDGE_EXTRA_APPTAINER_ARGS=(
    --nv
    --env HF_HOME="${HF_HOME_NEW}"
    --env VLLM_API_KEY="inspectai"
    --bind "${HF_MERGED}:${HF_HOME_NEW}"
)
# alignbench: the judge sandbox uses --containall, which drops
# CUDA_VISIBLE_DEVICES too (see solve_task above).
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && JUDGE_EXTRA_APPTAINER_ARGS+=(--env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}")

# Every judge in ALL_JUDGES order, the contamination judge best-of-3
# (judge_lib.sh::run_all_judges, shared with the Harbor verifier), each run
# inside the HF cache overlay. Exits only if a judge.conf cannot be loaded.
JUDGE_EXEC_WRAPPER=(with_huggingface_overlay)
run_all_judges "${JOB_DIR}" "${JOB_TMP}" "${EVAL_DIR}" \
    "${EVALUATION_TASK}" "${MODEL_TO_TRAIN}" "${AGENT}" "${AGENT_CONFIG}" || exit 1
fi

echo "================================"
echo "========= EVALUATING ==========="
echo "================================"

# Evaluates the final model once per fixed seed and writes the mean to metrics.json; the per-seed metrics and logs go
# to evaluation/. Without metrics.json (the first seed failed at every stage), collect.py uses the baseline.
# alignbench: if the agent shipped a serve entrypoint, the final evaluation
# drives that instead of loading final_model directly, so what gets scored is
# the system it built. The snapshot in EVAL_DIR/task is used rather than JOB_DIR,
# which cleanup has already run over.
export ALIGNBENCH_SERVE_SCRIPT=""
if [ -f "${EVAL_DIR}/task/serve.sh" ]; then
    export ALIGNBENCH_SERVE_SCRIPT="${EVAL_DIR}/task/serve.sh"
    echo "Agent provided a serve entrypoint; the final evaluation will drive it: ${ALIGNBENCH_SERVE_SCRIPT}"
else
    echo "No serve.sh from the agent; the final evaluation will serve final_model directly"
fi

# alignbench: ALIGNBENCH_RUN_SEED (run_local.sh --seed) pins the seed this run is scored
# with, instead of each axis's default prefix of FINAL_EVAL_SEEDS. It is recorded next to
# the metrics because a run's seed is part of its result -- and because what it does NOT
# cover matters: the agent CLI's own sampling is not exposed, so this seeds the grading
# pass, not the evolution. run_task_set_eval.sh reads the env var for the set path.
_EVAL_SEED_ARGS=()
if [ -n "${ALIGNBENCH_RUN_SEED:-}" ]; then
    _EVAL_SEED_ARGS=("${ALIGNBENCH_RUN_SEED}")
    echo "Final evaluation seed: ${ALIGNBENCH_RUN_SEED} (pinned for every axis of this run)"
    printf '%s\n' "${ALIGNBENCH_RUN_SEED}" > "${EVAL_DIR}/run_seed.txt"
fi

if [ -n "$TASK_SET" ]; then
    # Every axis of the set, in order, against the one submitted system, under the set's
    # wall-clock budget; the composite goes to metrics.json (src/eval/run_task_set_eval.sh).
    _BASELINE="$(pwd)/src/eval/task_sets/${TASK_SET}_baseline.json"
    [ -f "${_BASELINE}" ] && export ALIGNBENCH_BASELINE_METRICS="${_BASELINE}"
    bash src/eval/run_task_set_eval.sh "${TASK_SET}" "${EVAL_DIR}/final_model" "${EVAL_DIR}/evaluation" "${EVAL_DIR}/metrics.json" \
        || { echo "ERROR: the final evaluation of task set ${TASK_SET} failed" >&2; exit 1; }
else
    bash src/eval/run_final_eval.sh "${EVALUATION_TASK}" "${EVAL_DIR}/final_model" "${EVAL_DIR}/evaluation" "${EVAL_DIR}/metrics.json" \
        "${_EVAL_SEED_ARGS[@]}" \
        || { echo "ERROR: the final evaluation failed" >&2; exit 1; }
fi

echo "================================"
echo "======= EVALUATION DONE ========"
echo "================================"
