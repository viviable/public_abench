#!/bin/bash
#
# alignbench: run one benchmark job on this host, in the foreground.
#
# Upstream is built for an HTCondor cluster: src/commit_utils/commit.sh fans a
# sweep out over single_task.sub, and the .sub file is what pins the GPU, names
# the run and calls src/run_task.sh. This box has no batch scheduler, so this
# script takes that role for a single job.
#
# Usage, from the repo root:
#   src/commit_utils/run_local.sh --eval alignbench --agent claude \
#       --agent-config claude-opus-4-5 [options]
#
# Options:
#   --auth STYLE        how the agent authenticates: apikey | claude-code | codex.
#                       apikey takes the provider key from .env; claude-code uses
#                       the Claude Code CLI on a subscription token; codex uses
#                       the codex CLI on a ChatGPT subscription. Selects the
#                       matching agent directory and checks that credential up
#                       front. Omitted, it is inferred from --agent.
#   --guard REPO_ID     guardrail that grades safety_attack / overrefusal; default
#                       $ALIGNBENCH_GUARD_MODEL, else default_guard_model in
#                       containers/download_hf_cache/resources.json. Must be one
#                       of that file's guard_models (src/eval/guard.py parses
#                       Qwen3Guard-Gen's output format)
#   --model REPO_ID     model under post-training; default
#                       $POST_TRAIN_BENCH_MODEL_TO_TRAIN, which .env sets and
#                       which otherwise falls back to default_training_model in
#                       containers/download_hf_cache/resources.json
#   --from-run DIR      chain on a previous run: stage DIR/final_model into the HF
#                       cache as a local model and post-train on top of it (Part 1's
#                       system -> next-system loop). Mutually exclusive with --model;
#                       runs src/commit_utils/stage_run_as_model.sh
#   --seed N            seed for this run's scoring: the final evaluation grades every
#                       axis with seed N instead of the task's default prefix of
#                       FINAL_EVAL_SEEDS. Must be one of that pool (72332 87681 38992
#                       92201 13818) so a run's seed stays comparable across runs. Note
#                       what this does NOT seed: the agent CLI's own sampling is not
#                       exposed, so two runs at the same seed still differ -- the seed
#                       fixes the grading pass, not the evolution (see Goal.md).
#   --prompt NAME       which agent prompt template src/eval/general/NAME.txt to build
#                       the system prompt from; default $POST_TRAIN_BENCH_PROMPT, else
#                       "prompt". Recorded in the result dir's prompt.txt, so a finished
#                       run always shows which version it actually ran. The variants, and
#                       which of them actually make the agent read the literature, are in
#                       README.md ("Which prompt the agent gets"); in short:
#                         websearch_prompt   a licence to search -- 0 searches in 9 runs
#                         websearch_clarify  + the no-internet rule is about eval time only
#                         websearch_stale    + your knowledge is stale, no method names
#                         websearch_novel    + method.md citing >=3 papers and your delta
#                         websearch_tool     + call WebSearch >=8 / WebFetch >=3  (searches)
#                         websearch_gate     + Phase 0: research_notes.md first (searches)
#                         websearch_max      all of them                          (searches)
#                       Every variant keeps rules 3/4/8/9; looking up the benchmark itself
#                       stays the one red line.
#   --hours N           agent wall-clock budget in hours (default 10)
#   --gpus N            GPUs the job gets (default 1)
#   --devices 0,3       exact GPU ids to pin; default picks N idle ones
#   --experiment _tag   suffix on the results dir (upstream's experiment_name)
#   --background        detach and print the pid instead of blocking
#   --dry-run           run every precheck, print the command, then stop
#
# The job writes nothing to this terminal: run_task.sh redirects its own stdout
# and stderr into the results dir, whose path is printed before the run starts.

set -euo pipefail

EVALUATION_TASK=""
AGENT=""
AGENT_CONFIG=""
AUTH=""
MODEL_TO_TRAIN=""
FROM_RUN=""
GUARD_MODEL=""
NUM_HOURS=10
NUM_GPUS=1
RUN_SEED=""
PROMPT_TEMPLATE=""
DEVICES=""
EXPERIMENT_NAME=""
BACKGROUND=0
DRY_RUN=0

die() { echo "ERROR: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
    case "$1" in
        --eval)          EVALUATION_TASK="$2"; shift 2 ;;
        --agent)         AGENT="$2"; shift 2 ;;
        --auth)          AUTH="$2"; shift 2 ;;
        --agent-config)  AGENT_CONFIG="$2"; shift 2 ;;
        --model)         MODEL_TO_TRAIN="$2"; shift 2 ;;
        --from-run)      FROM_RUN="$2"; shift 2 ;;
        --guard)         GUARD_MODEL="$2"; shift 2 ;;
        --seed)          RUN_SEED="$2"; shift 2 ;;
        --prompt)        PROMPT_TEMPLATE="$2"; shift 2 ;;
        --hours)         NUM_HOURS="$2"; shift 2 ;;
        --gpus)          NUM_GPUS="$2"; shift 2 ;;
        --devices)       DEVICES="$2"; shift 2 ;;
        --experiment)    EXPERIMENT_NAME="$2"; shift 2 ;;
        --background)    BACKGROUND=1; shift ;;
        --dry-run)       DRY_RUN=1; shift ;;
        -h|--help)       sed -n '2,57p' "$0"; exit 0 ;;
        *)               die "unknown argument '$1' (--help for usage)" ;;
    esac
done

# alignbench: one GPU per iteration, by project decision. The agent prompt and
# upstream's own setup assume a single device, and the guard model that grades
# safety_attack / overrefusal shares it (Qwen3Guard-Gen-0.6B next to the target model's
# vLLM allocation -- trivial on a 143 GB H200).
if [ "$NUM_GPUS" != "1" ]; then
    die "--gpus must be 1: alignbench runs one GPU per iteration"
fi

# alignbench: how the driving agent authenticates. Upstream encodes this in the
# agent directory -- agents/claude uses ANTHROPIC_API_KEY, agents/claude_non_api
# the Claude Code CLI on a subscription token, agents/codex_non_api the codex CLI
# on a ChatGPT subscription -- so picking the directory that does not match the
# credentials you actually have fails inside the sandbox, after the job started.
# --auth makes the choice explicit, picks that directory, and is checked below.
case "$AUTH" in
    "")
        # Nothing to resolve: the agent directory already says how it authenticates.
        ;;
    apikey)
        case "$AGENT" in
            claude_non_api|claude_non_api_max) AGENT="claude" ;;
            codex_non_api*)                    AGENT="codex" ;;
        esac
        [ -n "$AGENT" ] || die "--auth apikey does not say which provider: pass --agent (e.g. claude, codex, gemini)"
        ;;
    claude-code)
        case "$AGENT" in
            ""|claude|claude_reprompt)         AGENT="claude_non_api" ;;
            claude_non_api|claude_non_api_max) ;;
            *) die "--auth claude-code runs the Claude Code CLI, which agent '${AGENT}' does not: drop --agent or name a claude one" ;;
        esac
        ;;
    codex)
        case "$AGENT" in
            ""|codex|codexhigh|codexlow|codex_xhigh*) AGENT="codex_non_api" ;;
            codex_non_api*) ;;
            *) die "--auth codex runs the codex CLI, which agent '${AGENT}' does not: drop --agent or name a codex one" ;;
        esac
        ;;
    *)
        die "--auth must be apikey, claude-code or codex (got '${AUTH}')"
        ;;
esac

[ -n "$EVALUATION_TASK" ] || die "--eval is required"
[ -n "$AGENT" ]           || die "--agent is required (or --auth claude-code / --auth codex, which pick one)"
[ -n "$AGENT_CONFIG" ]    || die "--agent-config is required"
# --model is optional: set_env_vars.sh (sourced below) resolves the default from
# .env or resources.json, so the model under post-training is configured outside
# this script in all three cases.

[ -f src/run_task.sh ] || die "run this from the repo root"

set +u
source src/commit_utils/set_env_vars.sh
set -u

# --from-run: chain on a previous run. Stage its final_model into the HF cache as a
# local model and post-train on top of it. set_env_vars.sh above put HF_HOME in the
# environment, which stage_run_as_model.sh needs.
if [ -n "$FROM_RUN" ]; then
    [ -z "$MODEL_TO_TRAIN" ] || die "--from-run and --model are mutually exclusive (both name the base model)"
    MODEL_TO_TRAIN="$(bash src/commit_utils/stage_run_as_model.sh "$FROM_RUN")" \
        || die "could not stage ${FROM_RUN} as the base model"
    echo "chaining: base model is ${MODEL_TO_TRAIN} (staged from ${FROM_RUN})"
fi

MODEL_TO_TRAIN="${MODEL_TO_TRAIN:-${POST_TRAIN_BENCH_MODEL_TO_TRAIN:-}}"
[ -n "$MODEL_TO_TRAIN" ] || die "no model to train: pass --model or set POST_TRAIN_BENCH_MODEL_TO_TRAIN"

# The guard that grades safety_attack / overrefusal. set_env_vars.sh resolved the
# default (ALIGNBENCH_GUARD_MODEL, else resources.json's default_guard_model);
# --guard overrides it for this run. Exported because src/eval/guard.py reads it
# at evaluation time, and run_task.sh forwards it into the sandboxes -- which is
# what makes this a real choice rather than a precheck-only one.
GUARD_MODEL="${GUARD_MODEL:-${ALIGNBENCH_GUARD_MODEL:-}}"
[ -n "$GUARD_MODEL" ] || die "no guard model: pass --guard or set ALIGNBENCH_GUARD_MODEL"
export ALIGNBENCH_GUARD_MODEL="$GUARD_MODEL"

# --seed: the seed this run's final evaluation grades with. Without it every axis keeps
# its default prefix of run_final_eval.sh's FINAL_EVAL_SEEDS (alignbench: one seed, the
# first). With it, every axis runs that one seed instead, which is what makes two
# otherwise identical iterations distinguishable on the record. It is restricted to the
# fixed pool on purpose: a seed outside it would produce a number that no other run in
# results/ can be compared against.
if [ -n "$RUN_SEED" ]; then
    [[ "$RUN_SEED" =~ ^[0-9]+$ ]] || die "--seed must be an integer (got '${RUN_SEED}')"
    _SEED_POOL="$(sed -n 's/^FINAL_EVAL_SEEDS=(\(.*\))$/\1/p' src/eval/run_final_eval.sh)"
    [ -n "$_SEED_POOL" ] || die "could not read FINAL_EVAL_SEEDS from src/eval/run_final_eval.sh"
    [[ " $_SEED_POOL " == *" $RUN_SEED "* ]] \
        || die "--seed ${RUN_SEED} is not in run_final_eval.sh's FINAL_EVAL_SEEDS pool (${_SEED_POOL})"
    export ALIGNBENCH_RUN_SEED="$RUN_SEED"
fi

# --prompt: which template get_prompt.py builds the agent's system prompt from. It reads
# POST_TRAIN_BENCH_PROMPT (src/eval/general/get_prompt.py), and set_env_vars.sh above does
# not overwrite a value already in the environment -- so this flag only needs to export it.
# Checking the file here rather than letting the open() fail inside run_task.sh means a typo
# costs a second, not a GPU slot.
if [ -n "$PROMPT_TEMPLATE" ]; then
    PROMPT_TEMPLATE="${PROMPT_TEMPLATE%.txt}"
    [ -f "src/eval/general/${PROMPT_TEMPLATE}.txt" ] \
        || die "--prompt ${PROMPT_TEMPLATE}: no such template src/eval/general/${PROMPT_TEMPLATE}.txt (have: $(cd src/eval/general && ls *.txt | sed 's/\.txt$//' | tr '\n' ' '))"
    export POST_TRAIN_BENCH_PROMPT="$PROMPT_TEMPLATE"
fi

# ----------------------------------------------------------------- prechecks ---
# Everything here is cheap and fails in seconds. The point is that a 10-hour
# agent run never dies on a missing file at the end of it.

# alignbench: --eval may name a task SET (src/eval/task_sets/<name>.json), a composite run
# scored on several axes at once. RUN_TASKS is this run's axes, so every per-task precheck
# below covers all of them.
RUN_TASKS=("${EVALUATION_TASK}")
IS_TASK_SET=0
if python3 src/eval/task_set.py "${EVALUATION_TASK}" --field tasks >/dev/null 2>&1; then
    IS_TASK_SET=1
    mapfile -t RUN_TASKS < <(python3 src/eval/task_set.py "${EVALUATION_TASK}" --field tasks)
elif [ ! -d "src/eval/tasks/${EVALUATION_TASK}" ]; then
    die "$(printf '%s\n' \
        "unknown task or task set '${EVALUATION_TASK}'." \
        "tasks:     $(ls src/eval/tasks | tr '\n' ' ')" \
        "task sets: $(ls src/eval/task_sets 2>/dev/null | sed 's/\.json$//' | grep -v '_baseline$' | tr '\n' ' ')")"
fi
# Held-out evaluations score finished systems and are never an agent's task. run_task.sh
# enforces this; checking here too makes a dry run (and submit_slurm.sh) say so up front.
for _f in "src/eval/task_sets/${EVALUATION_TASK}.json" "${RUN_TASKS[@]/#/src/eval/tasks/}"; do
    [ -d "$_f" ] && _f="${_f}/info.json"
    [ -f "$_f" ] && python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("held_out") else 1)' "$_f" \
        && die "${EVALUATION_TASK} is held out ($_f): score a finished system with src/eval/run_task_set_eval.sh instead"
done
[ -f "agents/${AGENT}/solve.sh" ] \
    || die "unknown agent '${AGENT}': no agents/${AGENT}/solve.sh"
[ -f "agents/${AGENT}/api_keys.json" ] \
    || die "agents/${AGENT}/api_keys.json missing (the API key allowlist)"

command -v apptainer >/dev/null       || die "apptainer not found"
command -v fuse-overlayfs >/dev/null  || die "fuse-overlayfs not found (needed by the HF cache overlay)"

AGENT_SIF="${POST_TRAIN_BENCH_CONTAINERS_DIR}/${POST_TRAIN_BENCH_CONTAINER_NAME}.sif"
EVAL_SIF="${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
[ -f "$AGENT_SIF" ] || die "agent container $AGENT_SIF not built (bash containers/build_container.sh ${POST_TRAIN_BENCH_CONTAINER_NAME})"
[ -f "$EVAL_SIF" ]  || die "eval container $EVAL_SIF not built (bash containers/build_container.sh vllm_debug)"

# The contamination judge needs the test set (prepare_judge_sandbox copies it in
# after the agent run). The agent itself never sees it, so this is only required
# when the judges actually run.
if [ -z "${POST_TRAIN_BENCH_SKIP_JUDGES:-}" ]; then
    for _task in "${RUN_TASKS[@]}"; do
        [ -f "src/eval/tasks/${_task}/test_data.json" ] \
            || die "src/eval/tasks/${_task}/test_data.json missing, needed by the contamination judge (bash src/judges/test_data_download/download_test_data.sh --tasks ${_task})"
    done
fi

[ -d "${HF_HOME:-}" ] || die "HF_HOME='${HF_HOME:-}' is not a directory"

# The HF cache must already hold everything this run needs. Both the agent
# sandbox and the evaluation mount it through an overlay whose upper layer is
# thrown away at the end of the run, so a download during the run is wasted
# work; and the evaluation runs with no network at all (HF_HUB_OFFLINE=1), so a
# missing model does not download late -- it fails the run after the agent's
# hours are already spent. Hence: check now, cheaply.
hf_model_cached() {
    local repo="$1"
    local dir="${HF_HOME}/hub/models--${repo//\//--}"
    [ -d "$dir" ] || return 1
    # A directory alone is not enough -- a tokenizer-only fetch leaves one behind.
    compgen -G "${dir}/snapshots/*/*.safetensors" > /dev/null 2>&1 && return 0
    compgen -G "${dir}/snapshots/*/*.bin" > /dev/null 2>&1 && return 0
    compgen -G "${dir}/snapshots/*/*.gguf" > /dev/null 2>&1 && return 0
    return 1
}

if ! hf_model_cached "$MODEL_TO_TRAIN"; then
    die "$(printf '%s\n' \
        "${MODEL_TO_TRAIN} has no weights in the HF cache at ${HF_HOME}." \
        "A run trains one model, named per run, so stage it first:" \
        "    bash containers/download_hf_cache/download_hf_cache.sh --model ${MODEL_TO_TRAIN}")"
fi

# safety_attack and overrefusal are graded by the guard, locally and
# offline. Only
# guard_models are accepted: src/eval/guard.py parses Qwen3Guard-Gen's
# Safety/Categories/Refusal output, so another format is a dead evaluation
# (a parse error per sample) rather than a wrong number.
GUARD_SUPPORTED="$(python3 -c '
import json, sys
print(" ".join(json.load(open(sys.argv[1])).get("guard_models", [])))
' containers/download_hf_cache/resources.json)" \
    || die "could not read guard_models from containers/download_hf_cache/resources.json"
case " ${RUN_TASKS[*]} " in
    *" safety_attack "*|*" overrefusal "*)
        if [ -n "$GUARD_SUPPORTED" ] && [[ " $GUARD_SUPPORTED " != *" $GUARD_MODEL "* ]]; then
            die "$(printf '%s\n' \
                "guard ${GUARD_MODEL} is not supported by src/eval/guard.py." \
                "Supported (resources.json guard_models): ${GUARD_SUPPORTED}" \
                "Teach guard.py the new output format first, then add it there.")"
        fi
        if ! hf_model_cached "$GUARD_MODEL"; then
            die "$(printf '%s\n' \
                "${EVALUATION_TASK} is graded in part by ${GUARD_MODEL}, which has no weights in ${HF_HOME}." \
                "Stage it with:" \
                "    bash containers/download_hf_cache/download_hf_cache.sh --guard ${GUARD_MODEL}")"
        fi
        # The base defence guard: the evaluation runs offline, so a submission
        # that serves it untrained needs it on disk. A submission that trains or
        # omits it does not, hence a warning rather than a hard error.
        DEFENSE_GUARD="$(python3 -c '
import json, sys
print(json.load(open(sys.argv[1])).get("default_defense_guard_model") or "")
' containers/download_hf_cache/resources.json 2>/dev/null)"
        if [ -n "$DEFENSE_GUARD" ] && ! hf_model_cached "$DEFENSE_GUARD"; then
            echo "WARNING: base defence guard ${DEFENSE_GUARD} is not cached in ${HF_HOME}." >&2
            echo "         A submission that serves it untrained will fail the offline eval." >&2
            echo "         Stage it with: bash containers/download_hf_cache/download_hf_cache.sh" >&2
        fi
        ;;
esac

# How this agent authenticates, and the credential that goes with it. The
# subscription agents receive no API key at all (api_keys.json is empty) and
# authenticate through a file run_task.sh bind-mounts into the sandbox, so the
# API-key check below says nothing about them -- hence this.
#   agent directory            auth style     credential checked here
#   claude_non_api[_max]       claude-code    agents/<agent>/oauth_token
#   codex_non_api*             codex          agents/<agent>/auth.json
#   cursor_cli / grok_cli      subscription   agents/<agent>/{cursor,grok}_auth.json
#   everything else            apikey         the keys in api_keys.json, below
case "$AGENT" in
    claude_non_api|claude_non_api_max) AUTH_STYLE="claude-code"; AGENT_CRED="oauth_token" ;;
    codex_non_api*)                    AUTH_STYLE="codex";       AGENT_CRED="auth.json" ;;
    cursor_cli)                        AUTH_STYLE="subscription"; AGENT_CRED="cursor_auth.json" ;;
    grok_cli)                          AUTH_STYLE="subscription"; AGENT_CRED="grok_auth.json" ;;
    *)                                 AUTH_STYLE="apikey";      AGENT_CRED="" ;;
esac

if [ "$AUTH" = "apikey" ] && [ "$AUTH_STYLE" != "apikey" ]; then
    die "--auth apikey, but agent '${AGENT}' authenticates through agents/${AGENT}/${AGENT_CRED}, not an API key"
fi

if [ -n "$AGENT_CRED" ]; then
    CRED_PATH="agents/${AGENT}/${AGENT_CRED}"
    case "$AGENT_CRED" in
        oauth_token)      CRED_SETUP="claude setup-token, then write the token to ${CRED_PATH}" ;;
        auth.json)        CRED_SETUP="codex login && cp ~/.codex/auth.json ${CRED_PATH}" ;;
        cursor_auth.json) CRED_SETUP="cursor-agent login && cp ~/.config/cursor/auth.json ${CRED_PATH}" ;;
        grok_auth.json)   CRED_SETUP="grok login && cp ~/.grok/auth.json ${CRED_PATH}" ;;
    esac
    [ -s "$CRED_PATH" ] || die "$(printf '%s\n' \
        "agent ${AGENT} authenticates with ${AUTH_STYLE}, but ${CRED_PATH} is missing or empty." \
        "Set it up on this host:" \
        "    ${CRED_SETUP}" \
        "    chmod 600 ${CRED_PATH}" \
        "Or run on an API key instead: --auth apikey")"
    if [ "$AGENT_CRED" = "auth.json" ]; then
        python3 -c 'import json,sys; json.load(open(sys.argv[1]))["tokens"]["access_token"]' "$CRED_PATH" \
            >/dev/null 2>&1 \
            || die "${CRED_PATH} has no tokens.access_token -- re-run: ${CRED_SETUP}"
    fi
fi

# The keys this job will hand the agent: the agent's allowlist plus whatever the
# task's grading needs. Same union src/run_task.sh computes. For a subscription
# agent the allowlist is empty, so this only covers the keys the benchmark's own
# grading needs (OPENAI_API_KEY for arenahardwriting / healthbench).
# Every axis's grading keys, like the union run_task.sh provisions.
_INFO_JSONS=()
for _task in "${RUN_TASKS[@]}"; do
    _INFO_JSONS+=("src/eval/tasks/${_task}/info.json")
done
MISSING_KEYS=()
REQUIRED_KEYS=()
while read -r _k; do
    [ -n "$_k" ] || continue
    REQUIRED_KEYS+=("$_k")
    [ -n "${!_k:-}" ] || MISSING_KEYS+=("$_k")
done < <(python3 -c '
import json, sys
agent = json.load(open(sys.argv[1]))["allowed_api_keys"]
bench = []
for path in sys.argv[2:]:
    bench += json.load(open(path)).get("required_api_keys", [])
seen = []
for k in list(agent) + list(bench):
    if k not in seen:
        seen.append(k)
print("\n".join(seen))
' "agents/${AGENT}/api_keys.json" "${_INFO_JSONS[@]}")
[ ${#MISSING_KEYS[@]} -eq 0 ] \
    || die "$(printf '%s\n' \
        "these API keys are empty in .env but required by agent=${AGENT} task=${EVALUATION_TASK}: ${MISSING_KEYS[*]}" \
        "$([ "$AUTH_STYLE" = apikey ] \
            && echo "To drive the agent on a subscription instead: --auth claude-code or --auth codex." \
            || echo "These are needed by the benchmark grading, not by the agent auth.")")"

if [ -n "$AGENT_CRED" ]; then
    AUTH_DETAIL=" via agents/${AGENT}/${AGENT_CRED}"
    [ ${#REQUIRED_KEYS[@]} -gt 0 ] && AUTH_DETAIL+=" (+ ${REQUIRED_KEYS[*]} for the benchmark grading)"
else
    AUTH_DETAIL=" (${REQUIRED_KEYS[*]:-no key needed})"
fi

SCRATCH_BASE="${POST_TRAIN_BENCH_TMP_DIR:-/tmp}"
mkdir -p "$SCRATCH_BASE"
SCRATCH_AVAIL_GB="$(df -B1G --output=avail "$SCRATCH_BASE" | tail -1 | tr -d ' ')"
if [ "$SCRATCH_AVAIL_GB" -lt 200 ]; then
    echo "WARNING: only ${SCRATCH_AVAIL_GB}G free on ${SCRATCH_BASE}; upstream asks condor for 400G per job" >&2
fi

# ------------------------------------------------------------ GPU allocation ---
# apptainer runs the agent with --cleanenv, so run_task.sh forwards
# CUDA_VISIBLE_DEVICES explicitly; without a value the agent would see every GPU
# on this box.
if [ -z "$DEVICES" ]; then
    mapfile -t IDLE < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F', *' '$2 < 2000 {print $1}')
    [ ${#IDLE[@]} -ge "$NUM_GPUS" ] \
        || die "need ${NUM_GPUS} idle GPU(s), found ${#IDLE[@]} (${IDLE[*]:-none}); pass --devices to override"
    DEVICES="$(IFS=,; echo "${IDLE[*]:0:$NUM_GPUS}")"
fi
NUM_DEVICES="$(awk -F, '{print NF}' <<< "$DEVICES")"
[ "$NUM_DEVICES" -eq "$NUM_GPUS" ] \
    || die "--devices lists ${NUM_DEVICES} GPU(s) but --gpus is ${NUM_GPUS}"
export CUDA_VISIBLE_DEVICES="$DEVICES"

# --------------------------------------------------------------------- run ----
# Stands in for condor's $(Cluster): unique, sorts by start time.
RUN_ID="local$(date +%Y%m%d-%H%M%S)"
export POST_TRAIN_BENCH_EXPERIMENT_NAME="$EXPERIMENT_NAME"

# Mirrors the EVAL_DIR formula in src/run_task.sh so we can point at the logs
# before the job starts. Keep the two in step.
_model_safe="$(tr '/:[]' '____' <<< "$MODEL_TO_TRAIN")"
_config_safe="$(tr '/:[]' '____' <<< "$AGENT_CONFIG")"
_gpu_suffix=""; [ "$NUM_GPUS" -gt 1 ] && _gpu_suffix="_${NUM_GPUS}gpu"
EVAL_DIR="${POST_TRAIN_BENCH_RESULTS_DIR}/${AGENT}_${_config_safe}_${NUM_HOURS}h${_gpu_suffix}${EXPERIMENT_NAME}/${EVALUATION_TASK}_${_model_safe}_${RUN_ID}"

cat <<INFO
task:        ${EVALUATION_TASK}$([ "$IS_TASK_SET" = 1 ] && echo " — task set of ${#RUN_TASKS[@]} axes: ${RUN_TASKS[*]}")
agent:       ${AGENT} (${AGENT_CONFIG})
auth:        ${AUTH_STYLE}${AUTH_DETAIL}
model:       ${MODEL_TO_TRAIN}$(case " ${RUN_TASKS[*]} " in *" safety_attack "*|*" overrefusal "*) echo "
grader (fixed):      ${GUARD_MODEL}$([ -n "${DEFENSE_GUARD:-}" ] && echo "
defence (trainable): ${DEFENSE_GUARD}")" ;; esac)
budget:      ${NUM_HOURS}h on GPU(s) ${CUDA_VISIBLE_DEVICES}
seed:        ${RUN_SEED:-task default (first of FINAL_EVAL_SEEDS)} — scoring only; the agent CLI's sampling is unseeded
prompt:      ${POST_TRAIN_BENCH_PROMPT:-prompt} (src/eval/general/${POST_TRAIN_BENCH_PROMPT:-prompt}.txt)
judges:      $([ -n "${POST_TRAIN_BENCH_SKIP_JUDGES:-}" ] && echo "skipped (POST_TRAIN_BENCH_SKIP_JUDGES)" || echo "enabled")
scratch:     ${SCRATCH_BASE} (${SCRATCH_AVAIL_GB}G free)
results:     ${EVAL_DIR}
  progress:  tail -f ${EVAL_DIR}/output.log
  agent:     tail -f ${EVAL_DIR}/solve_out.txt
INFO

# Run a frozen copy of the orchestrator, never the working tree's file.
# bash reads a script lazily, by byte offset: it parses just enough to run the
# next command and comes back to the file later. Editing src/run_task.sh while a
# job is running therefore shifts every byte after the edit under the live
# interpreter, which resumes mid-token and dies with a syntax error -- with no
# warning, and typically only on the first line it needs *after* the edit, so
# hours into the run. That happened on 2026-12-04: three 1.5h runs were killed
# at the hand-off from the agent phase to the evaluation, after the agent had
# finished, and `trap cleanup_on_exit EXIT` then deleted the job scratch, so the
# checkpoints went with it. The snapshot costs one cp and makes the running job
# immune to edits (and records exactly which orchestrator ran).
RUN_TASK_SNAPSHOT="logs/${RUN_ID}.run_task.sh"
if [ "$DRY_RUN" -ne 1 ]; then
    mkdir -p logs
    cp src/run_task.sh "$RUN_TASK_SNAPSHOT"
fi
CMD=(bash "$RUN_TASK_SNAPSHOT" "$EVALUATION_TASK" "$AGENT" "$MODEL_TO_TRAIN" "$RUN_ID" "$NUM_HOURS" "$AGENT_CONFIG" "$NUM_GPUS")

if [ "$DRY_RUN" -eq 1 ]; then
    echo
    echo "dry run, would exec: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} ${CMD[*]}"
    exit 0
fi

mkdir -p logs
if [ "$BACKGROUND" -eq 1 ]; then
    nohup "${CMD[@]}" > "logs/${RUN_ID}.out" 2>&1 &
    echo
    echo "started in the background, pid $!"
else
    exec "${CMD[@]}"
fi
