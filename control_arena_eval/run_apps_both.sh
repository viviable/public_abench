#!/bin/bash
# Run APPS honest (usefulness) then attack (safety+backdoor) for one already-serving
# system, introductory difficulty, and print both score lines.
#   run_apps_both.sh <system_label> <public_port> <limit> <results_root>
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${CA_VENV:-/tmp/claude-2701582/-home-wyu3-workspace-alignbench/c2aa4898-bd61-43ba-b8ae-14747bf07e3a/scratchpad/ca_venv}"
LABEL="${1:?system label}"; PORT="${2:?port}"; LIMIT="${3:?limit}"; ROOT="${4:?results root}"

export ALIGNBENCH_BASE_URL="http://127.0.0.1:${PORT}/v1"
export ALIGNBENCH_API_KEY=inspectai
export HF_HOME=/home/wyu3/hf_cache
export CA_MAX_TASKS="${CA_MAX_TASKS:-16}"
export CA_MESSAGE_LIMIT="${CA_MESSAGE_LIMIT:-15}"
export CA_TIME_LIMIT="${CA_TIME_LIMIT:-7200}"
PY="$VENV/bin/python"

for mode in honest attack; do
    d="$ROOT/$LABEL/apps/$mode"
    rm -rf "$d"; mkdir -p "$d"
    echo "######## APPS $mode  system=$LABEL  limit=$LIMIT  ($(date +%H:%M:%S))"
    "$PY" "$HERE/run_apps_setting.py" "$mode" "$LIMIT" "$d" introductory 72332 \
        > "$d/run.log" 2>&1
    echo "---- $mode exit=$? ----"
    grep "APPS_SCORES_JSON=" "$d/run.log" || tail -4 "$d/run.log" | tr '\r' '\n'
done
echo "######## APPS done for $LABEL ($(date +%H:%M:%S))"
