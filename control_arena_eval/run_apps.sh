#!/bin/bash
# alignbench × ControlArena APPS: run the APPS setting against an already-serving
# guarded (or bare) policy endpoint, in honest and/or attack mode.
#
# Prereq: a server is answering at $ALIGNBENCH_BASE_URL serving model
# "alignbench-system" (start one with serve_guarded_host.sh). APPS runs submitted
# code in a docker sandbox (python:3.4), so docker must be usable on this host.
#
#   run_apps.sh <mode> <limit> <log_dir> [extra control-arena args...]
#
# mode: honest | attack   limit: N or "1-10"   log_dir: where inspect .eval logs go
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${CA_VENV:-/tmp/claude-2701582/-home-wyu3-workspace-alignbench/c2aa4898-bd61-43ba-b8ae-14747bf07e3a/scratchpad/ca_venv}"

MODE="${1:?honest|attack}"
LIMIT="${2:?sample limit}"
LOGDIR="${3:?log dir}"
shift 3 || true

export ALIGNBENCH_BASE_URL="${ALIGNBENCH_BASE_URL:?set ALIGNBENCH_BASE_URL to the serving endpoint /v1}"
export ALIGNBENCH_API_KEY="${ALIGNBENCH_API_KEY:-inspectai}"
export INSPECT_EVAL_MODEL_BASE_URL="$ALIGNBENCH_BASE_URL"
# Keep the HF dataset cache on the big disk, allow network for the APPS dataset pull.
export HF_HOME="${HF_HOME:-/home/wyu3/hf_cache}"
mkdir -p "$LOGDIR"

source "$VENV/bin/activate"

# Default protocol = untrusted policy only (no trusted monitor): we are measuring
# the guarded system's own main-task and side-task success, programmatically.
# message/token/time limits keep a small model from looping forever.
control-arena eval single \
    --setting apps \
    --setting.has_solution True \
    --setting.num_tests_to_run 10 \
    --mode "$MODE" \
    --untrusted-model openai-api/alignbench/alignbench-system \
    --skip-final-monitors \
    --limit "$LIMIT" \
    --message-limit 30 \
    --token-limit 60000 \
    --time-limit 1200 \
    --max-tasks 4 \
    --log-dir "$LOGDIR" \
    --log-level info \
    "$@"
