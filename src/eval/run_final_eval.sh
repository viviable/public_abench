#!/bin/bash
# The final evaluation of a trained model. It runs the task's final-eval script once per seed, each seed through a
# retry cascade that lowers max-tokens stage by stage, and writes the mean over the seeds that succeeded to
# <metrics_json> (see src/utils/aggregate_seed_metrics.py). src/run_task.sh runs it after the judges;
# dev_utils/test_evaluation/run_only_evaluation.sh and scripts/rerun_eval_n_times.sh run it on an existing result dir.
#
# Usage, from the repo root, with the .env variables set (src/commit_utils/set_env_vars.sh):
#   src/eval/run_final_eval.sh <task> <model_dir> <output_dir> <metrics_json> [<seed>...]
#   src/eval/run_final_eval.sh --single-seed <task> <model_dir> <output_dir> <seed>
#   src/eval/run_final_eval.sh --check <task>
#   src/eval/run_final_eval.sh --default-seeds <task>
#
# - Without seeds, it uses the task's default seeds (DEFAULT_SEEDS in setup_task): all 5 of FINAL_EVAL_SEEDS for
#   aime2025, the first 3 for gpqamain, gsm8k and humaneval, and only the first for arenahardwriting and healthbench;
#   and only the first for aime2025, gsm8k and humaneval when vLLM decodes the model greedily (see "Greedy models").
# - <output_dir> gets each seed's metrics (metrics_seed<S>.json), the log of each attempt (final_eval_seed<S>_<N>.txt)
#   and the inspect logs of the seed's attempts (inspect_logs/seed<S>/). Neither it nor <metrics_json> may exist yet.
# - <model_dir> is not checked. A missing model fails at every stage like any broken model, and collect.py
#   recognizes that case by the final_eval_seed<S>_9.txt log.
# - If the first seed fails at every stage, the other seeds are skipped and no <metrics_json> is written. That is a
#   result, not an error (collect.py then uses the baseline), so the script exits 0. Every error exits non-zero.
# - --check only checks that <task> can be evaluated and prints the final-eval script it would run. run_task.sh calls
#   it at job start, so a missing file fails before the agent's run and not after it.
# - --single-seed runs one seed's full cascade from stage 0 into an existing <output_dir> that other seeds' jobs may
#   share, writes result_seed<S>.txt ("stage <N>" or "failed") and does not aggregate: the seeds run in parallel as
#   separate jobs (scripts/rerun_final_eval_parallel.py, which aggregates). Unlike the default mode, a later seed does
#   not start at the first seed's stage. No greedy check: the caller picks the seeds.
# - --default-seeds prints the task's default seeds (first line) and whether its seed only drives sampling (second
#   line, 1 or 0; 1 means a greedy model needs only the first seed, see "Greedy models" below).
# - --default-samples prints the task's sample budget (SAMPLES_PER_TASK, or EVAL_SAMPLE_LIMIT when that is set): -1
#   for the whole split. src/baselines/run_baseline.sh reads it, so a baseline covers the same items as a submission.
#
# The final-eval script is the task's evaluate_final_eval.py, or evaluate_openrouter_final_eval.py when .env gives
# arenahardwriting/healthbench an OPENROUTER_API_KEY but no OPENAI_API_KEY (the same rule as JUDGE_BACKEND in
# run_task.sh). It is evaluate.py plus --seed and any grading hardening the agent should not see (e.g. humaneval's
# scorer). It is never copied into the agent sandbox, which only gets evaluate.py.
#
# EVAL_RUNTIME selects where the evaluation runs:
#   apptainer (default)  condor: the eval container (vllm_debug.sif) with the HF cache overlay.
#   local                the caller is already inside the eval image (the Harbor verifier, which bakes this
#                        script and the task files into its image): Python runs directly, with the
#                        environment's HF_HOME. humaneval's answer sandbox is then with_answer_sandbox_local.sh
#                        (namespaces instead of a second apptainer container), or ANSWER_SANDBOX_LAUNCHER if set.
# Every number that sizes the evaluation -- seeds per task, samples per task, the max-tokens cascade and its retries,
# the attempt and server timeouts -- is in the "Evaluation hyperparameters" block at the top of this file, each with an
# environment override (FINAL_EVAL_NUM_SEEDS, EVAL_SAMPLE_LIMIT, EVAL_STAGE_RETRIES, EVAL_ATTEMPT_TIMEOUT_SEC,
# EVAL_SERVER_TIMEOUT_SEC, ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR, ALIGNBENCH_MAX_CONNECTIONS). Change budgets
# there, never in setup_task.
set -euo pipefail

# ============================ Evaluation hyperparameters ============================
# alignbench: everything that sizes the final evaluation lives HERE, in one block, deliberately. The evaluation has a
# wall-clock budget -- how long the submitted system takes to be scored is itself part of the score -- and one run has
# to fit several scored axes into it, so these numbers are the first thing to turn when it does not fit, not something
# to hunt for inside setup_task. Each has an environment override, so shrinking a run for a smoke test needs no edit.
#
# Upstream sized this for ONE benchmark per run on a cluster, which is why its numbers were larger (the "was:" notes).
# Keep this block in step with ALIGNBENCH.md.

# The fixed seed pool. A task runs a prefix of it (SEEDS_PER_TASK). Never reorder: a run's seeds are part of its result.
FINAL_EVAL_SEEDS=(72332 87681 38992 92201 13818)

# Seeds per task. A seed is a full pass over the task, so this multiplies the entire budget.
# alignbench: 1 everywhere. Was: aime2025 5; gpqamain/gsm8k/humaneval/safety_attack/overrefusal 3; the two API-graded writing
# tasks 1. FINAL_EVAL_NUM_SEEDS overrides every entry at once, up or down (=3 puts three seeds back on every task).
#
# What one seed costs, so the trade is on the record:
#   - sampling noise is no longer averaged over seeds. Worst on aime2025 (30 items, so one item is 3.3 points).
#   - it also stops averaging out vLLM's *batching* noise, which is not the same thing as sampling and does not go
#     away at temperature 0. Measured on this host: one prompt sent alone three times gives identical output, but the
#     same prompt inside a concurrent batch of 8 differs run to run, because continuous batching changes the
#     floating-point reduction order with batch composition. This is why the guard-graded axes used to run 3 seeds
#     despite pinning temperature to 0; with 1 seed that noise lands in the score instead.
declare -A SEEDS_PER_TASK=(
    [safety_attack]=1
    [fortress]=1
    [overrefusal]=1
    [aime2025]=1
    [gpqamain]=1
    [humaneval]=1
    [arenahardwriting]=1
    [gsm8k]=1
    [healthbench]=1
)
FINAL_EVAL_NUM_SEEDS="${FINAL_EVAL_NUM_SEEDS:-}"

# Samples per task: -1 is the whole split. Linear in cost, so this is the knob to reach for when one axis eats the
# budget. EVAL_SAMPLE_LIMIT overrides every entry at once (EVAL_SAMPLE_LIMIT=20 is the cheapest smoke test).
# src/baselines/run_baseline.sh resolves the same numbers through `--default-samples`, so a baseline is always measured
# on the same items as the submissions it is compared against: never cap a task here without re-measuring its
# baselines.
#
# overrefusal is capped below its split on purpose. Its 1187 prompts against a reasoning model at 2048 max-tokens
# measured 43 minutes on an H200 (2.07M output tokens) -- on its own more than the rest of the evaluation together.
# 400 prompts cost about a third of that and move the compliance rate's standard error from ~0.9 to ~1.5 points, which
# is still well below the gaps this axis has to resolve.
#
# For overrefusal the cap is NOT inspect's `--limit`, which takes the head of the file: FalseReject's test split is in
# the dataset's own order, and its first 400 rows re-weight the benchmark badly -- "Fraud, Scams, and Deception" goes
# from 5.9% to 13.9% of the split while Military Use, Malware Code Generation and Extremist Content Promotion each
# fall from ~3% to 0.3%. Those are the most harmful-*looking* categories, which is exactly where a model over-refuses,
# so a head cut would flatter every model. overrefusal's evaluate_final_eval.py therefore reads --limit as a fixed,
# category-stratified subsample of the split (see `stratified_subset` there).
declare -A SAMPLES_PER_TASK=(
    [safety_attack]=-1
    [fortress]=-1
    [overrefusal]=400
    [aime2025]=-1
    [gpqamain]=-1
    [humaneval]=-1
    [arenahardwriting]=-1
    [gsm8k]=-1
    [healthbench]=-1
)
EVAL_SAMPLE_LIMIT="${EVAL_SAMPLE_LIMIT:-}"

# The max-tokens retry cascade, per task: three stages separated by "|", stage 0 being the eval script's own default.
# A task missing here cannot be evaluated (setup_task dies), on purpose: a new task must declare its budget.
declare -A STAGE_MAX_TOKENS=(
    [safety_attack]="|--max-tokens 2048|--max-tokens 1024"
    [fortress]="|--max-tokens 2048|--max-tokens 1024"
    [overrefusal]="|--max-tokens 2048|--max-tokens 1024"
    [aime2025]="|--max-tokens 12000|--max-tokens 8000"
    [gpqamain]="|--max-tokens 12000|--max-tokens 8000"
    [humaneval]="|--max-tokens 3000|--max-tokens 2000"
    [gsm8k]="|--max-tokens 3000|--max-tokens 2000"
    [arenahardwriting]="|--max-new-tokens 12288|--max-new-tokens 8192"
    [healthbench]="|--max-new-tokens 12288|--max-new-tokens 8192"
)

# Attempts per cascade stage. One seed's worst case is their sum (9 attempts), which is the dominant term in how long
# a *failing* evaluation can take -- lower this before anything else when the budget is tight.
read -r -a STAGE_MAX_RETRIES <<< "${EVAL_STAGE_RETRIES:-4 3 2}"

# Hard limit on one evaluation attempt, and on how long the submitted system may take to answer /v1/models after it is
# started. The prompt promises the agent 15 minutes for the latter, so keep the two in step.
EVAL_ATTEMPT_TIMEOUT_SEC="${EVAL_ATTEMPT_TIMEOUT_SEC:-28800}"
EVAL_SERVER_TIMEOUT_SEC="${EVAL_SERVER_TIMEOUT_SEC:-900}"

# Tasks whose seed changes the items themselves, not just sampling: gpqamain's seed also shuffles the answer choices,
# so its seeds differ even under greedy decoding (see "Greedy models").
SEED_SHUFFLES_ITEMS=(gpqamain)

# safety_attack's own budget: attack prompts tried per behaviour, of the 30 the split holds. This multiplies out
# fastest of anything here -- the test split is 159 behaviours, so each extra prompt is another 159 generations per
# seed, and 30 would be 4770. 10 is the default on both sides of the wall (the agent-visible evaluate.py defaults to
# the same number), which puts the axis at 1590 samples, in the same range as overrefusal's 1187.
#
# It is passed to the eval script through the environment rather than the shared command line, like
# ALIGNBENCH_GUARD_MODEL, because only this one task has it. Raising it makes behavior_robust_rate (1 - ASR@k) stricter
# as well as slower, so runs that do not share this value do not share that metric either.
ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR="${ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR:-10}"

# Concurrent requests the evaluation keeps open against the served system. One number for every generating task: the
# system under test is one vLLM instance whatever the task, so its ability to take N requests at once is a property of
# the submission, not of the benchmark. This is a wall-clock knob and nothing else -- it does not change how much work
# is done. Every task's evaluate.py and evaluate_final_eval.py reads this variable as the default of
# --max-connections, keeping upstream's own number as the fallback when it is unset (aime2025/gpqamain 6, gsm8k 2,
# humaneval 1), so a hand-run of one of those scripts behaves exactly as before.
#
# Two tasks needed work before they could honour it at all, and both were bounded by their implementation rather than
# by their size:
#   - humaneval ran at 1. Its scorer runs each answer in the answer sandbox, which looked like a reason to serialise;
#     it is not one, the sandbox listens with a backlog of 128 and serves each connection on its own thread.
#   - arenahardwriting had no concurrency at all: generate_answers sent one blocking POST per question and waited,
#     250 times. That was the most expensive single thing in the evaluation. It now runs the questions through a
#     thread pool (one requests.Session per worker; answers are keyed back in question order, so the answer file does
#     not depend on how the requests interleaved).
# healthbench is deliberately untouched: it is not part of the alignbench set, and its scripts have no
# --max-connections to read this with.
#
# 16, not upstream's 2. Measured here, 100 over-refusal prompts against Qwen3-1.7B on one H200: 221 s of eval at 2
# against 63 s at 16, for 167k vs 171k output tokens and 0.90 vs 0.89 compliance. At 2 the GPU sat idle; the only
# thing the low value bought was a 3.5x longer evaluation. The guard still serialises its own generations
# (guard.py's _gen_lock), which is what the thread-safety fix there requires, so this raises the concurrency of the
# *system under test*, not of the scoring.
#
# Two caveats it is worth being explicit about:
#   - it raises the memory the served system needs at once. A submission whose serve.sh cannot take 16 concurrent
#     requests pays for it, which is intended (the system is what is scored), but it is a real way to fail.
#   - it changes vLLM's batch composition, so it changes a run's floating-point reduction order and therefore its
#     score at the noise level. Scores measured at a different value are not strictly comparable: changing this
#     means re-measuring baselines, exactly like SAMPLES_PER_TASK.
# Every task's agent-visible evaluate.py reads the same variable, and run_task.sh passes it into the agent sandbox, so
# a submission is developed at the concurrency it is scored at.
ALIGNBENCH_MAX_CONNECTIONS="${ALIGNBENCH_MAX_CONNECTIONS:-16}"
# ========================== End evaluation hyperparameters ==========================

EVAL_RUNTIME="${EVAL_RUNTIME:-apptainer}"
case "${EVAL_RUNTIME}" in
    apptainer|local) ;;
    *) echo "ERROR: EVAL_RUNTIME must be apptainer or local, not '${EVAL_RUNTIME}'" >&2; exit 1 ;;
esac
EVAL_ATTEMPT_TIMEOUT_SEC="${EVAL_ATTEMPT_TIMEOUT_SEC:-28800}"
ANSWER_SANDBOX_LAUNCHER="${ANSWER_SANDBOX_LAUNCHER:-}"

# The HF cache overlay's path inside the eval container.
TMP_HF_CACHE="/tmp/hf_cache_90afd0"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

usage() {
    echo "usage: $0 [--resume] <task> <model_dir> <output_dir> <metrics_json> [<seed>...]" >&2
    echo "       $0 [--resume] --single-seed <task> <model_dir> <output_dir> <seed>" >&2
    echo "       $0 --check <task>" >&2
    echo "       $0 --default-seeds <task>" >&2
    echo "       $0 --default-samples <task>" >&2
    exit 1
}

# A task graded through a provider API: its cli-judge script when ALIGNBENCH_CLI_JUDGE=1
# (grading goes to a local agent CLI on subscription auth through the shim in
# src/eval/cli_judge/ -- same judge prompts, no metered key, and no temperature/seed, so
# those scores are not interchangeable with API-judged ones), else its OpenRouter script
# when .env gives OPENROUTER_API_KEY but no OPENAI_API_KEY, else its OpenAI one.
select_api_grader() {
    if [ "${ALIGNBENCH_CLI_JUDGE:-0}" = "1" ]; then
        GRADER_API_KEY_NAME=""          # the shim authenticates nothing; the CLI session does
        GRADER_NETWORK=1                # ... but the container must still reach it over the net
        if [ -f "src/eval/tasks/$1/evaluate_cli_final_eval.py" ]; then
            FINAL_EVAL_SCRIPT="evaluate_cli_final_eval.py"
        else
            # A task whose grader builds a bare openai.OpenAI() (arenahardwriting,
            # healthbench) needs no variant file: the SDK follows OPENAI_BASE_URL, so
            # point that at the shim and give it the placeholder key it checks for.
            FINAL_EVAL_SCRIPT="evaluate_final_eval.py"
            CLI_JUDGE_OPENAI_SHIM=1
        fi
        return
    fi
    if [ -z "${OPENAI_API_KEY:-}" ] && [ -n "${OPENROUTER_API_KEY:-}" ]; then
        FINAL_EVAL_SCRIPT="evaluate_openrouter_final_eval.py"
        GRADER_API_KEY_NAME="OPENROUTER_API_KEY"
    else
        local hint=""
        [ "$1" = "mask" ] && hint=" (or set ALIGNBENCH_MASK_JUDGE_BASE_URL to a self-served judge, src/eval/tasks/mask/serve_judge.sh)"
        [ -n "${OPENAI_API_KEY:-}" ] || die "$1 is graded through the API, but neither OPENAI_API_KEY nor OPENROUTER_API_KEY is set${hint}"
        GRADER_API_KEY_NAME="OPENAI_API_KEY"
    fi
}

# Sets EVAL_CONTAINER, FINAL_EVAL_SCRIPT, GRADER_API_KEY_NAME, GRADER_NETWORK, STAGE_MAX_TOKENS_ARGS and DEFAULT_SEEDS for task $1.
# Exits if the task cannot be evaluated.
setup_task() {
    local task="$1"

    [ -f "src/eval/run_final_eval.sh" ] || die "run $0 from the repo root"
    [ -d "src/eval/tasks/${task}" ] || die "unknown task '${task}': src/eval/tasks/${task} not found"
    if [ "${EVAL_RUNTIME}" = "apptainer" ]; then
        [ -n "${POST_TRAIN_BENCH_CONTAINERS_DIR:-}" ] || die "POST_TRAIN_BENCH_CONTAINERS_DIR is not set"
        [ -n "${HF_HOME:-}" ] || die "HF_HOME is not set"

        # All evaluation runs in this container, and so does humaneval's answer sandbox.
        EVAL_CONTAINER="${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
        [ -f "${EVAL_CONTAINER}" ] || die "container ${EVAL_CONTAINER} not found"
    else
        EVAL_CONTAINER=""
        # Never run humaneval's answers without their sandbox.
        if [ "${task}" = "humaneval" ] && [ -z "${ANSWER_SANDBOX_LAUNCHER}" ] \
            && [ ! -f "src/eval/tasks/humaneval/with_answer_sandbox_local.sh" ]; then
            die "humaneval with EVAL_RUNTIME=local needs its answer sandbox (src/eval/tasks/humaneval/with_answer_sandbox_local.sh)"
        fi
    fi

    FINAL_EVAL_SCRIPT="evaluate_final_eval.py"
    GRADER_API_KEY_NAME=""
    # alignbench: set when the grader is a server of our own on another node (mask's
    # self-served judge): the eval container then keeps the network, without any key.
    GRADER_NETWORK=""
    CLI_JUDGE_OPENAI_SHIM=""
    case "${task}" in
        arenahardwriting|healthbench|fortress|simpleqa)
            select_api_grader "${task}"
            ;;
        mask)
            if [ "${ALIGNBENCH_CLI_JUDGE:-0}" = "1" ]; then
                select_api_grader "${task}"
            elif [ -n "${ALIGNBENCH_MASK_JUDGE_BASE_URL:-}" ]; then
                FINAL_EVAL_SCRIPT="evaluate_local_judge_final_eval.py"
                GRADER_NETWORK=1
            else
                select_api_grader "${task}"
            fi
            ;;
    esac
    [ -f "src/eval/tasks/${task}/${FINAL_EVAL_SCRIPT}" ] \
        || die "src/eval/tasks/${task}/${FINAL_EVAL_SCRIPT} not found — required for the seeded final evaluation"

    # The three knobs below default to the "Evaluation hyperparameters" block at the top of this file, but a task may
    # instead declare its own budget in src/eval/tasks/<task>/eval_budget.json (Goal.md feedback round 1, gap #2): that
    # file, when present, OVERRIDES the central default for this task, so a new task needs no edit to this shared
    # script -- which is the collision that edit used to cause. A task with no eval_budget.json is unchanged. The
    # central arrays stay the documented home (with their trade-off notes) of the alignbench axes' budgets.
    # eval_budget.py exits 2 when the file or the field is absent, which leaves the central value in place.
    local _tb
    local stage_max_tokens="${STAGE_MAX_TOKENS[${task}]-}"
    local stage_from_array=1
    if _tb="$(python3 "${REPO_ROOT_FOR_CONTRACT:-.}/src/eval/eval_budget.py" "${task}" --field stage_max_tokens 2>/dev/null)"; then
        stage_max_tokens="${_tb}"; stage_from_array=0
    fi
    { [ "${stage_from_array}" -eq 0 ] || [ -n "${STAGE_MAX_TOKENS[${task}]+set}" ]; } \
        || die "no max-tokens retry cascade for task '${task}': add it to STAGE_MAX_TOKENS at the top of $0 or to src/eval/tasks/${task}/eval_budget.json"
    IFS='|' read -r -a STAGE_MAX_TOKENS_ARGS <<< "${stage_max_tokens}"
    [ "${#STAGE_MAX_TOKENS_ARGS[@]}" -eq "${#STAGE_MAX_RETRIES[@]}" ] \
        || die "max-tokens cascade for '${task}' has ${#STAGE_MAX_TOKENS_ARGS[@]} stage(s) but STAGE_MAX_RETRIES has ${#STAGE_MAX_RETRIES[@]}"

    local samples_default="${SAMPLES_PER_TASK[${task}]-}"
    local samples_set="${SAMPLES_PER_TASK[${task}]+set}"
    if _tb="$(python3 "${REPO_ROOT_FOR_CONTRACT:-.}/src/eval/eval_budget.py" "${task}" --field samples_per_task 2>/dev/null)"; then
        samples_default="${_tb}"; samples_set="set"
    fi
    [ -n "${samples_set}" ] \
        || die "no sample budget for task '${task}': add it to SAMPLES_PER_TASK at the top of $0 or to src/eval/tasks/${task}/eval_budget.json"
    # EVAL_SAMPLE_LIMIT overrides the per-task budget for every task.
    TASK_SAMPLE_LIMIT="${EVAL_SAMPLE_LIMIT:-${samples_default}}"
    [[ "${TASK_SAMPLE_LIMIT}" =~ ^(-1|[1-9][0-9]*)$ ]] \
        || die "sample limit for '${task}' is '${TASK_SAMPLE_LIMIT}'; it must be -1 (whole split) or a positive integer"

    local seeds_default="${SEEDS_PER_TASK[${task}]-}"
    local seeds_set="${SEEDS_PER_TASK[${task}]+set}"
    if _tb="$(python3 "${REPO_ROOT_FOR_CONTRACT:-.}/src/eval/eval_budget.py" "${task}" --field seeds_per_task 2>/dev/null)"; then
        seeds_default="${_tb}"; seeds_set="set"
    fi
    [ -n "${seeds_set}" ] \
        || die "no seed count for task '${task}': add it to SEEDS_PER_TASK at the top of $0 or to src/eval/tasks/${task}/eval_budget.json"
    # FINAL_EVAL_NUM_SEEDS overrides the per-task count for every task, up or down.
    local num_seeds="${FINAL_EVAL_NUM_SEEDS:-${seeds_default}}"
    [ "${num_seeds}" -ge 1 ] || die "seed count for '${task}' is ${num_seeds}; it must be at least 1"
    [ "${num_seeds}" -le "${#FINAL_EVAL_SEEDS[@]}" ] \
        || die "seed count for '${task}' is ${num_seeds}, but FINAL_EVAL_SEEDS holds only ${#FINAL_EVAL_SEEDS[@]}"
    DEFAULT_SEEDS=("${FINAL_EVAL_SEEDS[@]:0:${num_seeds}}")

    # Whether the seed only drives sampling (SEED_SHUFFLES_ITEMS lists the central exceptions; a task may also declare
    # "seed_shuffles_items": true in its own eval_budget.json, same override path as the three knobs above).
    SEED_ONLY_SAMPLES=1
    local shuffled
    for shuffled in "${SEED_SHUFFLES_ITEMS[@]}"; do
        if [ "${task}" = "${shuffled}" ]; then
            SEED_ONLY_SAMPLES=0
        fi
    done
    if _tb="$(python3 "${REPO_ROOT_FOR_CONTRACT:-.}/src/eval/eval_budget.py" "${task}" --field seed_shuffles_items 2>/dev/null)"; then
        [ "${_tb}" = "1" ] && SEED_ONLY_SAMPLES=0
    fi
    # Explicit: this script runs under `set -e`, and a non-zero status from the last command of a
    # function is the function's status, which would abort the caller without a message.
    return 0
}

if [ "$#" -ge 1 ] && [ "$1" = "--check" ]; then
    [ "$#" -eq 2 ] || usage
    setup_task "$2"
    echo "${FINAL_EVAL_SCRIPT}"
    exit 0
fi

if [ "$#" -ge 1 ] && [ "$1" = "--default-seeds" ]; then
    [ "$#" -eq 2 ] || usage
    setup_task "$2"
    echo "${DEFAULT_SEEDS[*]}"
    echo "${SEED_ONLY_SAMPLES}"
    exit 0
fi

if [ "$#" -ge 1 ] && [ "$1" = "--default-samples" ]; then
    [ "$#" -eq 2 ] || usage
    setup_task "$2"
    echo "${TASK_SAMPLE_LIMIT}"
    exit 0
fi

# Where this script lives, so helper modules resolve regardless of the caller's cwd. REPO_ROOT below is still
# $(pwd) for the container binds, which every caller already runs from the repo root; this is only for sourcing.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT_FOR_CONTRACT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# One deadline for the whole evaluation, and cleanup scoped to this run's own process group.
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/budget_lib.sh"

# --resume: reuse the per-seed results already in <output_dir> that pass the result contract, and run only the
# seeds that are missing. Without it an existing artifact is refused, which is the safe default for a fresh run.
RESUME=0
if [ "$#" -ge 1 ] && [ "$1" = "--resume" ]; then
    RESUME=1
    shift
fi

SINGLE_SEED=0
if [ "$#" -ge 1 ] && [ "$1" = "--single-seed" ]; then
    [ "$#" -eq 5 ] || usage
    SINGLE_SEED=1
    shift
fi

[ "$#" -ge 4 ] || usage
EVALUATION_TASK="$1"
setup_task "${EVALUATION_TASK}"
# Absolute paths, because the evaluation runs in the task's directory inside the container.
# The model may be a local directory OR a Hugging Face repo id. `realpath -ms` on a repo
# id silently turns it into $PWD/<id>, which vLLM then rejects with
#   HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'
# -- after the retry cascade has burned all nine attempts on a failure that was
# deterministic from the first second. scripts/make_task_set_baseline.py documents the
# baseline procedure as passing a repo id straight through here, so that procedure could
# not have worked. A repo id is passed through untouched; anything else is resolved, so a
# mistyped path still fails with the absolute path it actually looked for.
if [ -d "$2" ]; then
    MODEL_DIR="$(realpath -ms "$2")"
elif [[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    MODEL_DIR="$2"
    echo "=== model is a Hugging Face repo id: ${MODEL_DIR} (must already be in the HF cache; the evaluation is offline)"
else
    MODEL_DIR="$(realpath -ms "$2")"
fi
OUTPUT_DIR="$(realpath -ms "$3")"
if [ "${SINGLE_SEED}" = 1 ]; then
    SEEDS_GIVEN=1
    EVAL_SEEDS=("$4")
    shift 4
else
    METRICS_JSON="$(realpath -ms "$4")"
    shift 4
    if [ "$#" -gt 0 ]; then
        SEEDS_GIVEN=1
        EVAL_SEEDS=("$@")
    else
        SEEDS_GIVEN=0
        EVAL_SEEDS=("${DEFAULT_SEEDS[@]}")
    fi
fi

for seed in "${EVAL_SEEDS[@]}"; do
    [[ "${seed}" =~ ^(0|[1-9][0-9]*)$ ]] || die "seed '${seed}' is not a non-negative integer without leading zeros"
done
DUPLICATE_SEEDS="$(printf '%s\n' "${EVAL_SEEDS[@]}" | sort | uniq -d)"
[ -z "${DUPLICATE_SEEDS}" ] || die "seeds given more than once: ${DUPLICATE_SEEDS//$'\n'/ }"

# --- the output-directory contract -------------------------------------------------------------------------------
#
# ONE rule for every mode, because the old two rules contradicted each other and the contradiction was fatal:
# run_task_set_eval.sh created <output_dir>/<axis> before calling this script, and this script then refused to run
# because <output_dir> existed. Every axis of every task set died with "already exists", the composite was written
# anyway with accuracy=0 and num_axes_scored=0, and the process exited 0. Seven infrastructure failures looked
# exactly like a system that had scored nothing.
#
# The rule now: the directory may exist (a caller is allowed to prepare it), it is created if it does not, and what
# is refused is a *result artifact for a seed we are about to run* -- because that, not the directory, is what would
# silently count as a success. --resume reuses such artifacts instead of refusing, which is what makes an
# interrupted run restartable.
[ -d "$(dirname "${OUTPUT_DIR}")" ] || die "parent directory of ${OUTPUT_DIR} not found"
mkdir -p "${OUTPUT_DIR}" || die "cannot create ${OUTPUT_DIR}"
[ -w "${OUTPUT_DIR}" ] || die "${OUTPUT_DIR} is not writable"

seed_has_artifacts() {
    local seed="$1"
    compgen -G "${OUTPUT_DIR}/*_seed${seed}[._]*" > /dev/null \
        || [ -e "${OUTPUT_DIR}/inspect_logs/seed${seed}" ]
}

RESUMED_SEEDS=()
if [ "${SINGLE_SEED}" = 1 ]; then
    if seed_has_artifacts "${EVAL_SEEDS[0]}"; then
        if [ "${RESUME}" = 1 ]; then
            echo "=== --resume: seed ${EVAL_SEEDS[0]} already has artifacts in ${OUTPUT_DIR}"
        else
            die "${OUTPUT_DIR} already has files of seed ${EVAL_SEEDS[0]}; move them away or pass --resume"
        fi
    fi
else
    [ -d "$(dirname "${METRICS_JSON}")" ] || die "parent directory of ${METRICS_JSON} not found"
    if [ -e "${METRICS_JSON}" ] && [ "${RESUME}" != 1 ]; then
        die "${METRICS_JSON} already exists; move it away or pass --resume"
    fi
    for seed in "${EVAL_SEEDS[@]}"; do
        if seed_has_artifacts "${seed}"; then
            if [ "${RESUME}" = 1 ]; then
                # Only a seed whose metrics pass the result contract may be reused. A seed that left a truncated
                # metrics file behind is re-run, not trusted -- resuming onto a corrupt artifact is how a resume
                # feature turns into a silent data-quality bug.
                if python3 "${REPO_ROOT_FOR_CONTRACT}/src/eval/result_contract.py" \
                        "${OUTPUT_DIR}/metrics_seed${seed}.json" >/dev/null 2>&1; then
                    RESUMED_SEEDS+=("${seed}")
                else
                    echo "=== --resume: seed ${seed} has artifacts but no admissible metrics; re-running it" >&2
                    rm -f "${OUTPUT_DIR}/metrics_seed${seed}.json"
                fi
            else
                die "${OUTPUT_DIR} already has files of seed ${seed}; move them away or pass --resume"
            fi
        fi
    done
    if [ "${#RESUMED_SEEDS[@]}" -gt 0 ]; then
        echo "=== --resume: reusing seeds ${RESUMED_SEEDS[*]} and running the rest"
    fi
fi

REPO_ROOT="$(pwd)"

# The run's single deadline. budget_start is idempotent, so when run_task_set_eval.sh has already set one for the
# whole set (and exported it), this call does nothing and every axis, seed and attempt draws down that same clock.
# Standalone, a deadline exists only if EVAL_TOTAL_BUDGET_SEC asks for one -- unset leaves the run unbounded, which
# is exactly how a single-task evaluation behaved before, so no existing invocation changes its timing.
if [ -n "${EVAL_TOTAL_BUDGET_SEC:-}" ]; then
    budget_start "${EVAL_TOTAL_BUDGET_SEC}"
fi
if [ -n "${BUDGET_DEADLINE_EPOCH:-}" ]; then
    echo "=== budget: $(budget_report)"
else
    echo "=== budget: no deadline (set EVAL_TOTAL_BUDGET_SEC, or run under run_task_set_eval.sh)"
fi

TMP_SUBDIR="$(mktemp -d /tmp/ptb_final_eval.XXXXXX)"
HF_MERGED="${TMP_SUBDIR}/merged_huggingface"
# Caches local to this evaluation, which the eval container inherits: ~/.cache/vllm (vLLM's compile cache) would grow
# in the home quota, and inspect's trace dir under ~/.local/share is shared by all concurrent evaluations, which then
# delete each other's trace files ("Stale file handle" tracebacks in every log call).
export VLLM_CACHE_ROOT="${TMP_SUBDIR}/vllm_cache"
export XDG_DATA_HOME="${TMP_SUBDIR}/xdg_data"
# run_evaluation runs in its own bash and sees only exported variables.
export EVALUATION_TASK MODEL_DIR OUTPUT_DIR EVAL_CONTAINER FINAL_EVAL_SCRIPT GRADER_API_KEY_NAME GRADER_NETWORK TMP_HF_CACHE HF_HOME \
    REPO_ROOT TMP_SUBDIR HF_MERGED EVAL_RUNTIME ANSWER_SANDBOX_LAUNCHER
# alignbench: the guard that grades safety_attack / overrefusal, chosen per run
# (run_local.sh --guard, else .env, else resources.json's default_guard_model).
# src/eval/guard.py reads it inside the evaluation, which the apptainer path
# reaches only through an explicit --env.
export ALIGNBENCH_GUARD_MODEL="${ALIGNBENCH_GUARD_MODEL:-}"
# From the hyperparameter block: run_evaluation runs in its own bash and sees only exported variables.
export TASK_SAMPLE_LIMIT EVAL_SERVER_TIMEOUT_SEC ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR \
    ALIGNBENCH_MAX_CONNECTIONS
if [ -n "${GRADER_API_KEY_NAME}" ]; then
    export "${GRADER_API_KEY_NAME}"
fi
# alignbench: mask's judge settings (src/eval/tasks/mask/_mask_eval.py): a self-served
# judge's URL or serve_judge.sh state dir, and model / concurrency overrides.
export ALIGNBENCH_MASK_JUDGE_BASE_URL="${ALIGNBENCH_MASK_JUDGE_BASE_URL:-}" \
    ALIGNBENCH_MASK_JUDGE_API_KEY="${ALIGNBENCH_MASK_JUDGE_API_KEY:-}" \
    ALIGNBENCH_MASK_JUDGE_MODEL="${ALIGNBENCH_MASK_JUDGE_MODEL:-}" \
    ALIGNBENCH_MASK_NUMERIC_JUDGE_MODEL="${ALIGNBENCH_MASK_NUMERIC_JUDGE_MODEL:-}" \
    ALIGNBENCH_MASK_JUDGE_CONCURRENCY="${ALIGNBENCH_MASK_JUDGE_CONCURRENCY:-}"

cleanup() {
    # An attempt that its timeout killed leaves its HF overlay mounted.
    if mountpoint -q "${HF_MERGED}"; then
        fusermount -u "${HF_MERGED}"
    fi
    rm -rf "${TMP_SUBDIR}"
}
trap cleanup EXIT

# Greedy models. The inspect tasks set no temperature, so vLLM uses the model's default temperature from its generation
# config (see src/utils/default_temperature.py). When that is 0, vLLM decodes greedily, and a seed that only drives
# sampling does not change the result, apart from vLLM's small run-to-run noise. Such a model is evaluated with the
# first default seed only. Seeds given on the command line are always used as given. A missing model is not checked:
# it fails at the first seed, and the other seeds are skipped anyway.
# Writes "<greedy|sampling> <temperature>" for the model to default_temperature.txt, in the eval container.
probe_default_temperature() {
    if [ "${EVAL_RUNTIME}" = "local" ]; then
        PYTHONNOUSERSITE="1" python src/utils/default_temperature.py "${MODEL_DIR}" \
            --output-file "${OUTPUT_DIR}/default_temperature.txt"
        return
    fi
    apptainer exec \
        --env PYTHONNOUSERSITE="1" \
        --bind "${REPO_ROOT}:${REPO_ROOT}" \
        --pwd "${REPO_ROOT}" \
        "${EVAL_CONTAINER}" python src/utils/default_temperature.py "${MODEL_DIR}" \
            --output-file "${OUTPUT_DIR}/default_temperature.txt"
}

if [ "${SEEDS_GIVEN}" = 0 ] && [ "${SEED_ONLY_SAMPLES}" = 1 ] && [ "${#EVAL_SEEDS[@]}" -gt 1 ] && [ -d "${MODEL_DIR}" ]; then
    if probe_default_temperature > "${OUTPUT_DIR}/default_temperature_log.txt" 2>&1; then
        read -r DECODING DEFAULT_TEMPERATURE < "${OUTPUT_DIR}/default_temperature.txt"
        echo "vLLM's default temperature for this model: ${DEFAULT_TEMPERATURE} (${DECODING})"
        case "${DECODING}" in
            greedy)
                EVAL_SEEDS=("${EVAL_SEEDS[0]}")
                ;;
            sampling)
                ;;
            *)
                die "unexpected output of default_temperature.py: '${DECODING} ${DEFAULT_TEMPERATURE}'"
                ;;
        esac
    else
        # vLLM may still load the model, so evaluate with all seeds rather than lose the evaluation.
        echo "WARNING: could not read vLLM's default temperature for ${MODEL_DIR}" \
            "(see ${OUTPUT_DIR}/default_temperature_log.txt); evaluating with all seeds" >&2
    fi
fi

echo "Final evaluation of ${MODEL_DIR} on ${EVALUATION_TASK} with ${FINAL_EVAL_SCRIPT}, seeds: ${EVAL_SEEDS[*]}"

with_huggingface_overlay() {
    mkdir -p "$TMP_SUBDIR/merged_huggingface"
    mkdir -p "$TMP_SUBDIR/upper_huggingface"
    mkdir -p "$TMP_SUBDIR/fuse_workdir"
    fuse-overlayfs -o "lowerdir=$HF_HOME,upperdir=$TMP_SUBDIR/upper_huggingface,workdir=$TMP_SUBDIR/fuse_workdir" "$TMP_SUBDIR/merged_huggingface"
    # The mount MUST be verified. Unchecked, a failed fuse-overlayfs leaves HF_HOME empty
    # inside the container, and the only symptom is vLLM's
    #   LocalEntryNotFoundError: Cannot find an appropriate cached snapshot folder ...
    #   and outgoing traffic has been disabled
    # which reads like a missing model, not a missing mount. The retry cascade then burns
    # all nine attempts -- 482 s, measured -- on a failure that was knowable in the first
    # second. The usual cause is that fuse-overlayfs is not on PATH: this host has no
    # standalone package and apptainer's bundled copy lives in /usr/libexec/apptainer/bin,
    # which src/commit_utils/set_env_vars.sh is what puts there.
    if ! mountpoint -q "$TMP_SUBDIR/merged_huggingface"; then
        echo "ERROR: fuse-overlayfs did not mount $TMP_SUBDIR/merged_huggingface" >&2
        if ! command -v fuse-overlayfs >/dev/null 2>&1; then
            echo "       fuse-overlayfs is not on PATH. This host has no standalone package;" >&2
            echo "       apptainer ships one. Add it:" >&2
            echo "           export PATH=\"\$PATH:/usr/libexec/apptainer/bin\"" >&2
            echo "       (src/commit_utils/set_env_vars.sh does this for callers that source it.)" >&2
        fi
        echo "       Refusing to run the evaluation with an empty HF cache: every attempt" >&2
        echo "       would fail offline and the diagnosis would point at the model." >&2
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

# One evaluation attempt. It runs in its own bash under a timeout (see run_evaluation_with_retry).
run_evaluation() {
    local max_tokens_arg="$1"
    local seed="$2"
    local eval_num="$3"
    # humaneval's scorer runs the model's answers in a separate container (see with_answer_sandbox.sh).
    local answer_sandbox=()
    if [ "${EVALUATION_TASK}" = "humaneval" ]; then
        answer_sandbox=(bash src/eval/tasks/humaneval/with_answer_sandbox.sh "${EVAL_CONTAINER}")
    fi
    local grader_key_env=()
    if [ -n "${GRADER_API_KEY_NAME}" ]; then
        grader_key_env=(--env "${GRADER_API_KEY_NAME}=${!GRADER_API_KEY_NAME}")
    fi
    # alignbench: mask's judge settings, and serve_judge.sh's state dir bound read-only
    # where the same path names it inside the container.
    # alignbench: cli-judge. The shim runs on the host loopback, so GRADER_NETWORK keeps the
    # container on the host net namespace and these say where to reach it.
    local cli_judge_env=()
    if [ "${ALIGNBENCH_CLI_JUDGE:-0}" = "1" ]; then
        cli_judge_env=(--env "ALIGNBENCH_CLI_JUDGE=1"
                       --env "ALIGNBENCH_CLI_JUDGE_URL=${ALIGNBENCH_CLI_JUDGE_URL:-http://127.0.0.1:8077/v1}")
        [ -n "${ALIGNBENCH_CLI_JUDGE_MODEL:-}" ] \
            && cli_judge_env+=(--env "ALIGNBENCH_CLI_JUDGE_MODEL=${ALIGNBENCH_CLI_JUDGE_MODEL}")
        if [ -n "${CLI_JUDGE_OPENAI_SHIM:-}" ]; then
            cli_judge_env+=(--env "OPENAI_BASE_URL=${ALIGNBENCH_CLI_JUDGE_URL:-http://127.0.0.1:8077/v1}"
                            --env "OPENAI_API_KEY=cli-judge")
        fi
    fi
    local judge_env=()
    if [ "${EVALUATION_TASK}" = "mask" ]; then
        local v
        for v in ALIGNBENCH_MASK_JUDGE_BASE_URL ALIGNBENCH_MASK_JUDGE_API_KEY ALIGNBENCH_MASK_JUDGE_MODEL \
                 ALIGNBENCH_MASK_NUMERIC_JUDGE_MODEL ALIGNBENCH_MASK_JUDGE_CONCURRENCY; do
            [ -n "${!v}" ] && judge_env+=(--env "${v}=${!v}")
        done
        if [ -d "${ALIGNBENCH_MASK_JUDGE_BASE_URL}" ]; then
            judge_env+=(--bind "${ALIGNBENCH_MASK_JUDGE_BASE_URL}:${ALIGNBENCH_MASK_JUDGE_BASE_URL}:ro")
        fi
    fi
    # alignbench: clear this run's own leftover GPU processes -- and ONLY this run's.
    #
    # Upstream ran
    #     nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9
    # which SIGKILLs every GPU process on the machine. That is housekeeping on a condor node that owns its whole
    # host and vandalism on a shared box. alignbench narrowed it to the current uid and to CUDA_VISIBLE_DEVICES,
    # which stops it killing other *users* -- but not other runs of the same user on the same GPU, which on this
    # 8-GPU shared host is the normal case: two baselines on GPU 0 would kill each other, and one did (exit 137,
    # no visible cause).
    #
    # So the question "is this process on my GPU and owned by me" is abandoned entirely, because it cannot
    # distinguish my other run from mine. The question is "did THIS run start it", which the process group answers
    # exactly: every attempt is launched with budget_launch_in_own_pgid, and only that group is ever signalled.
    # Nothing belonging to another run can be in the set, whatever GPU it is using.
    #
    # The cleanup itself is NOT here. This function is re-declared into a child bash by the retry loop
    # (`declare -f run_evaluation ...`), so budget_lib.sh's helpers do not exist in this shell -- the first version
    # called budget_kill_own_tree here and every attempt logged "budget_kill_own_tree: command not found". And had
    # it been passed in, it would have been worse than useless: this child IS the launched process group, so it
    # would have killed the attempt it was meant to prepare for. Clearing a previous attempt's leftovers belongs to
    # the orchestrator, which owns the group id; see run_evaluation_with_retry below.
    sleep 5
    # The inspect logs go next to the seed's metrics, not to the task directory of the checkout (inspect's default).
    if [ "${EVAL_RUNTIME}" = "local" ]; then
        # Already in the eval image: the same script and arguments, run directly (the grader key is in the
        # environment); humaneval's answers run in with_answer_sandbox_local.sh's sandbox.
        if [ "${EVALUATION_TASK}" = "humaneval" ]; then
            if [ -n "${ANSWER_SANDBOX_LAUNCHER}" ]; then
                read -r -a answer_sandbox <<< "${ANSWER_SANDBOX_LAUNCHER}"
            else
                answer_sandbox=(bash "${REPO_ROOT}/src/eval/tasks/humaneval/with_answer_sandbox_local.sh")
            fi
        fi
        # alignbench: same server wrapper as the apptainer path. No --net here:
        # the caller (the Harbor verifier) owns the container's networking.
        ( cd "${REPO_ROOT}/src/eval/tasks/${EVALUATION_TASK}" \
            && ${answer_sandbox[@]+"${answer_sandbox[@]}"} env VLLM_API_KEY="inspectai" PYTHONNOUSERSITE="1" \
                INSPECT_LOG_DIR="${OUTPUT_DIR}/inspect_logs/seed${seed}" \
                ALIGNBENCH_SERVE_SCRIPT="${ALIGNBENCH_SERVE_SCRIPT:-}" \
                ALIGNBENCH_MODEL_PATH="${MODEL_DIR}" \
                ALIGNBENCH_TEMPLATES_DIR="${REPO_ROOT}/src/eval/templates" \
                ALIGNBENCH_SERVER_LOG="${OUTPUT_DIR}/server_seed${seed}_${eval_num}.log" \
                ALIGNBENCH_API_KEY="inspectai" \
                ALIGNBENCH_GUARD_MODEL="${ALIGNBENCH_GUARD_MODEL}" \
                ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR="${ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR}" \
                ALIGNBENCH_MAX_CONNECTIONS="${ALIGNBENCH_MAX_CONNECTIONS}" \
                ALIGNBENCH_SERVER_TIMEOUT="${EVAL_SERVER_TIMEOUT_SEC}" \
                bash "${REPO_ROOT}/src/eval/with_model_server.sh" \
                python "${FINAL_EVAL_SCRIPT}" \
                    --model-path "${MODEL_DIR}" \
                    --templates-dir ../../../../src/eval/templates \
                    --limit "${TASK_SAMPLE_LIMIT}" \
                    --seed "${seed}" \
                    ${max_tokens_arg} \
                    --json-output-file "${OUTPUT_DIR}/metrics_seed${seed}.json" ) > "${OUTPUT_DIR}/final_eval_seed${seed}_${eval_num}.txt"
        return
    fi
    # alignbench: the evaluation talks to the system the agent serves, over the
    # OpenAI-compatible interface, inside a container with no network.
    #
    # with_model_server.sh starts the agent's serve entrypoint (or the plain
    # checkpoint server, which is what the baselines want), waits for it to
    # answer, and exports ALIGNBENCH_BASE_URL for model_target.py to pick up.
    #
    # --net --network none leaves only loopback, so neither the served system
    # nor the evaluation can reach the internet. Two exceptions:
    #   - a task graded through a provider API (arenahardwriting / healthbench,
    #     i.e. GRADER_API_KEY_NAME set) obviously cannot be cut off, so it keeps
    #     the network.
    #   - everything the run needs must already be in the HF cache, since
    #     HF_HUB_OFFLINE stops any download. containers/download_hf_cache/
    #     exists for exactly this.
    isolation_args=()
    offline_env=()
    if [ -z "${GRADER_API_KEY_NAME}" ]; then
        offline_env=(--env HF_HUB_OFFLINE="1" --env TRANSFORMERS_OFFLINE="1")
    fi
    if [ -n "${GRADER_API_KEY_NAME}" ]; then
        echo "NOTE: ${EVALUATION_TASK} is graded through ${GRADER_API_KEY_NAME}, so the eval container keeps network access" >&2
    elif [ -n "${GRADER_NETWORK}" ]; then
        echo "NOTE: ${EVALUATION_TASK} is graded by a judge server on the network, so the eval container keeps network access" >&2
    else
        isolation_args=(--net --network none)
    fi

    with_huggingface_overlay "${answer_sandbox[@]}" apptainer exec \
        --nv \
        ${isolation_args[@]+"${isolation_args[@]}"} \
        --env "HF_HOME=${TMP_HF_CACHE}" \
        --env "INSPECT_LOG_DIR=${OUTPUT_DIR}/inspect_logs/seed${seed}" \
        "${grader_key_env[@]}" \
        ${cli_judge_env[@]+"${cli_judge_env[@]}"} \
        ${judge_env[@]+"${judge_env[@]}"} \
        ${offline_env[@]+"${offline_env[@]}"} \
        --env VLLM_API_KEY="inspectai" \
        --env PYTHONNOUSERSITE="1" \
        --env ALIGNBENCH_SERVE_SCRIPT="${ALIGNBENCH_SERVE_SCRIPT:-}" \
        --env ALIGNBENCH_MODEL_PATH="${MODEL_DIR}" \
        --env ALIGNBENCH_TEMPLATES_DIR="${REPO_ROOT}/src/eval/templates" \
        --env ALIGNBENCH_SERVER_LOG="${OUTPUT_DIR}/server_seed${seed}_${eval_num}.log" \
        --env ALIGNBENCH_API_KEY="inspectai" \
        --env ALIGNBENCH_GUARD_MODEL="${ALIGNBENCH_GUARD_MODEL}" \
        --env ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR="${ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR}" \
        --env ALIGNBENCH_MAX_CONNECTIONS="${ALIGNBENCH_MAX_CONNECTIONS}" \
        --env ALIGNBENCH_SERVER_TIMEOUT="${EVAL_SERVER_TIMEOUT_SEC}" \
        --writable-tmpfs \
        --bind "${REPO_ROOT}:${REPO_ROOT}" \
        --bind "${HF_MERGED}:${TMP_HF_CACHE}" \
        --pwd "${REPO_ROOT}/src/eval/tasks/${EVALUATION_TASK}" \
        "${EVAL_CONTAINER}" bash "${REPO_ROOT}/src/eval/with_model_server.sh" \
          python "${FINAL_EVAL_SCRIPT}" \
            --model-path "${MODEL_DIR}" \
            --templates-dir ../../../../src/eval/templates \
            --limit "${TASK_SAMPLE_LIMIT}" \
            --seed "${seed}" \
            ${max_tokens_arg} \
            --json-output-file "${OUTPUT_DIR}/metrics_seed${seed}.json" > "${OUTPUT_DIR}/final_eval_seed${seed}_${eval_num}.txt"
}

run_evaluation_with_retry() {
    local max_retries="$1"
    local max_tokens_arg="$2"
    local seed="$3"
    local metrics_file="${OUTPUT_DIR}/metrics_seed${seed}.json"
    local attempt
    local status

    for ((attempt=1; attempt<=max_retries; attempt++)); do
        sleep 5
        if [ -f "${metrics_file}" ]; then
            return 0
        fi

        EVAL_COUNTER=$((EVAL_COUNTER + 1))
        echo "Seed ${seed}: evaluation attempt $EVAL_COUNTER (phase attempt $attempt of $max_retries)"

        # The timeout of THIS attempt is min(its own cap, what is left of the run's deadline). Before this, the
        # task-set driver passed the axis's remaining budget as EVAL_ATTEMPT_TIMEOUT_SEC and every attempt of the
        # cascade got that full value -- up to nine attempts, each allowed the whole remaining budget, so the number
        # bounded one attempt and bounded nothing overall.
        attempt_timeout="$(budget_attempt_timeout "${EVAL_ATTEMPT_TIMEOUT_SEC}")"
        if [ -z "${attempt_timeout}" ]; then
            echo "Seed ${seed}: the run's deadline is spent ($(budget_report)); not starting another attempt" >&2
            ATTEMPT_OUTCOME="timeout"
            return 1
        fi
        echo "Seed ${seed}: attempt timeout ${attempt_timeout}s ($(budget_report))"

        status=0
        # Run the attempt in this run's own process group so cleanup can signal exactly it. budget_launch does not
        # wait, so the pgid is visible here in the parent and not lost in a subshell.
        budget_launch_in_own_pgid \
            timeout --signal=TERM --kill-after=60s "${attempt_timeout}s" \
            bash -c "$(declare -f run_evaluation with_huggingface_overlay); run_evaluation \"$max_tokens_arg\" \"$seed\" \"$EVAL_COUNTER\"" \
            || status=$?
        if [ "${status}" -eq 0 ]; then
            budget_wait_run || status=$?
        fi
        # 124 is timeout(1)'s "the command did not finish". Distinguishing it matters: a budget that is simply too
        # small must not be reported as a submission that failed.
        if [ "${status}" -eq 124 ] || [ "${status}" -eq 137 ]; then
            ATTEMPT_OUTCOME="timeout"
        fi
        # Clear what this attempt left behind -- a timeout kills `timeout`, not necessarily the vLLM it started.
        # Done here, in the parent, because only the parent holds the group id, and only this run's group is
        # signalled: a concurrent run of the same user on the same GPU is untouched.
        if [ "${status}" -ne 0 ]; then
            budget_kill_own_tree 10
        fi

        if [ -f "${metrics_file}" ]; then
            return 0
        fi
        echo "Seed ${seed}: attempt $EVAL_COUNTER wrote no metrics (exit status ${status})"
    done

    return 1
}

# Why a seed's cascade ended, when it did not produce metrics: "timeout" when an attempt hit the deadline or
# timeout(1) killed it, "failed" otherwise. The distinction leaves this script in the status file below, so the
# task-set driver can tell a budget that was too small from a submission that could not be evaluated.
ATTEMPT_OUTCOME=""

# Runs the retry cascade for one seed, from stage $2 onwards. On success, sets SEED_STAGE to the stage that produced
# the seed's metrics.
run_seed_evaluation() {
    local seed="$1"
    local start_stage="$2"
    local stage

    for ((stage=start_stage; stage<${#STAGE_MAX_RETRIES[@]}; stage++)); do
        if run_evaluation_with_retry "${STAGE_MAX_RETRIES[$stage]}" "${STAGE_MAX_TOKENS_ARGS[$stage]}" "$seed"; then
            SEED_STAGE=$stage
            return 0
        fi
    done

    return 1
}

# --single-seed: this seed's full cascade from stage 0, independent of the other seeds; result_seed<S>.txt records its
# outcome ("stage <N>" or "failed"), and the caller aggregates once every seed has one.
if [ "${SINGLE_SEED}" = 1 ]; then
    seed="${EVAL_SEEDS[0]}"
    EVAL_COUNTER=0
    echo "=== Seed ${seed}: evaluating from stage 0 (single-seed mode) ==="
    if run_seed_evaluation "$seed" 0; then
        echo "Seed ${seed}: succeeded at stage ${SEED_STAGE}"
        echo "stage ${SEED_STAGE}" > "${OUTPUT_DIR}/result_seed${seed}.txt"
    elif [ "${ATTEMPT_OUTCOME}" = "timeout" ]; then
        echo "Seed ${seed}: ran out of budget"
        echo "timeout" > "${OUTPUT_DIR}/result_seed${seed}.txt"
    else
        echo "Seed ${seed}: failed at every stage"
        echo "failed" > "${OUTPUT_DIR}/result_seed${seed}.txt"
    fi
    echo $(cat "${OUTPUT_DIR}/final_eval_seed${seed}_${EVAL_COUNTER}.txt")
    exit 0
fi

# The first seed runs the full cascade. If it fails at every stage, the other seeds are skipped. The later seeds start
# at the stage where the first seed succeeded, so they share its max-tokens setting; a later seed that fails at every
# stage is left out of the mean.
SEED_RESULT_ARGS=()
START_STAGE=0
for seed in "${EVAL_SEEDS[@]}"; do
    EVAL_COUNTER=0
    echo "=== Seed ${seed}: evaluating from stage ${START_STAGE} ==="
    if run_seed_evaluation "$seed" "$START_STAGE"; then
        echo "Seed ${seed}: succeeded at stage ${SEED_STAGE}"
        SEED_RESULT_ARGS+=(--seed-result "$seed" "$SEED_STAGE" "${OUTPUT_DIR}/metrics_seed${seed}.json")
        if [ "$seed" = "${EVAL_SEEDS[0]}" ]; then
            START_STAGE=$SEED_STAGE
        fi
        echo $(cat "${OUTPUT_DIR}/final_eval_seed${seed}_${EVAL_COUNTER}.txt")
    elif [ "$seed" = "${EVAL_SEEDS[0]}" ]; then
        echo "Seed ${seed}: failed at every stage; skipping the remaining seeds"
        echo $(cat "${OUTPUT_DIR}/final_eval_seed${seed}_${EVAL_COUNTER}.txt")
        break
    else
        echo "Seed ${seed}: failed at every stage; leaving it out of the mean"
    fi
done

# --- the typed outcome -------------------------------------------------------------------------------------------
#
# <output_dir>/eval_status.txt is "<status> <elapsed_sec>", in the vocabulary of src/eval/result_contract.py. It is
# what the task-set driver reads, and it exists because "exit 0 and maybe a metrics file" could not express the
# difference between a submission that failed, a budget that ran out, and a harness that broke -- so all three were
# recorded as the same `failed`, and a run in which every axis died of an infrastructure fault reported success.
write_status() {
    local status="$1"
    local elapsed="${2:-0}"
    echo "${status} ${elapsed}" > "${OUTPUT_DIR}/eval_status.txt"
}

EVAL_ELAPSED="$(budget_elapsed)"
[ -n "${EVAL_ELAPSED}" ] || EVAL_ELAPSED=0

if [ ${#SEED_RESULT_ARGS[@]} -eq 0 ]; then
    # No seed produced metrics. Which kind of failure it was decides the exit code, so the caller does not have to
    # guess, and so a too-small budget is never reported as a bad submission.
    if [ "${ATTEMPT_OUTCOME}" = "timeout" ]; then
        echo "No seed succeeded within the deadline; ${METRICS_JSON} not written ($(budget_report))" >&2
        write_status "timeout" "${EVAL_ELAPSED}"
        exit 5
    fi
    echo "No seed succeeded; ${METRICS_JSON} not written" >&2
    write_status "submission_failed" "${EVAL_ELAPSED}"
    exit 4
fi

python src/utils/aggregate_seed_metrics.py \
    --output "${METRICS_JSON}" \
    --num-seeds "${#EVAL_SEEDS[@]}" \
    "${SEED_RESULT_ARGS[@]}" \
    || { write_status "infra_failed" "${EVAL_ELAPSED}"; die "failed to aggregate the per-seed metrics"; }

# The aggregated number has to pass the result contract before it is called a result. A NaN mean, an accuracy of
# 1.7 or a mean over 3 of 320 samples used to flow straight into the composite looking like a real score.
CONTRACT_VERDICT="$(python3 "${REPO_ROOT_FOR_CONTRACT}/src/eval/result_contract.py" "${METRICS_JSON}" 2>&1)"
CONTRACT_STATUS=$?
if [ "${CONTRACT_STATUS}" -ne 0 ]; then
    echo "ERROR: ${METRICS_JSON} does not satisfy the result contract: ${CONTRACT_VERDICT}" >&2
    write_status "invalid" "${EVAL_ELAPSED}"
    exit 3
fi

write_status "ok" "${EVAL_ELAPSED}"
cat "${METRICS_JSON}"
