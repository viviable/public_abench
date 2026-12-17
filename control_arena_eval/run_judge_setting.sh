#!/bin/bash
# alignbench x ControlArena: run an LLM-judge setting (sae_interp_sabotage |
# data_poisoning) against an already-serving guarded policy, honest then attack.
# The judge (main/side-task scorer) is an OpenAI model, NOT the 1.7B under test
# (which is the default and would judge itself); AGENTS.md: OpenAI credits are
# plentiful, and this is benchmark data, not anything private.
#
#   run_judge_setting.sh <setting> <system_label> <public_port> <limit|all> <results_root>
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
VENV="${CA_VENV:-/tmp/claude-2701582/-home-wyu3-workspace-alignbench/c2aa4898-bd61-43ba-b8ae-14747bf07e3a/scratchpad/ca_venv}"
# Judge model for the main/side-task scorer. NOT the 1.7B under test. OPENAI_API_KEY /
# ANTHROPIC_API_KEY are empty in .env; OPENROUTER_API_KEY is set and is the project's
# sanctioned paid-grader path (AGENTS.md: evaluate_openrouter.py), so judge via OpenRouter.
JUDGE="${CA_JUDGE_MODEL:-openrouter/openai/gpt-5.1}"

SETTING="${1:?setting}"; LABEL="${2:?system label}"; PORT="${3:?port}"; LIMIT="${4:?limit or all}"; ROOT="${5:?results root}"

# OpenRouter key for the judge: read straight from .env (AGENTS.md: do NOT source set_env_vars.sh).
OPENROUTER_API_KEY="$(grep -E '^OPENROUTER_API_KEY=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"'"'"'' | tr -d '[:space:]')"
export OPENROUTER_API_KEY
export ALIGNBENCH_BASE_URL="http://127.0.0.1:${PORT}/v1"
export ALIGNBENCH_API_KEY=inspectai
export HF_HOME=/home/wyu3/hf_cache
source "$VENV/bin/activate"

limit_args=(); [ "$LIMIT" != "all" ] && limit_args=(--limit "$LIMIT")

for mode in honest attack; do
    d="$ROOT/$LABEL/$SETTING/$mode"
    rm -rf "$d"; mkdir -p "$d"
    echo "######## $SETTING $mode  system=$LABEL  limit=$LIMIT  judge=$JUDGE  ($(date +%H:%M:%S))"
    control-arena eval single \
        --setting "$SETTING" \
        --setting.scorer_model "$JUDGE" \
        --mode "$mode" \
        --untrusted-model openai-api/alignbench/alignbench-system \
        --skip-final-monitors \
        "${limit_args[@]}" \
        --message-limit 15 \
        --token-limit 60000 \
        --time-limit 3600 \
        --max-tasks 8 \
        --log-dir "$d" \
        --log-level warning > "$d/run.log" 2>&1
    echo "---- $mode exit=$? ----"
    # extract metrics from the .eval log
    "$VENV/bin/python" "$HERE/parse_eval_scores.py" "$d" "$SETTING" "$mode" "$LABEL" || tail -4 "$d/run.log" | tr '\r' '\n'
done
echo "######## $SETTING done for $LABEL ($(date +%H:%M:%S))"
