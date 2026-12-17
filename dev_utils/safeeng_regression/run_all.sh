#!/bin/bash
# The CPU/mock regression suite for the harness rework. No GPU, no network, no model weights, no paid API calls.
#
#   bash dev_utils/safeeng_regression/run_all.sh [name ...]
#
# With no arguments it runs every test; with names it runs the matching ones. Each test is standalone and prints
# "<n> passed, <m> failed"; this wrapper reports the roll-up and exits non-zero if any test failed.
#
# Coverage against the acceptance list (see dev_utils/safeeng_regression/README.md for the full map):
#
#   1. task set start-up, per-axis results, aggregation, no directory conflict   test_task_set_orchestration.sh
#   2. all-failed / partial / timeout / invalid / out-of-range metrics           test_task_set_orchestration.sh
#                                                                               test_result_contract.py
#   3. one global deadline over retries/seeds/axes; cleanup spares other runs    test_budget_and_scoping.sh
#                                                                               test_task_set_orchestration.sh
#   4. a real adversarial submission cannot read hidden data, edit metrics, see other     test_sandbox_boundary.py
#      GPUs or reach the network
#   5. ASR denominators, n=5, per-metric utility and throughput gates, parameter counts  test_track_b_score.py
#   6. dev feedback carries no per-item judgement; sampling has no task-type marker      test_track_b_score.py
#   7. a changed protocol/judge/parser cannot reuse an old cache                 test_protocol.py
#   8. a frozen submission replays with traceable provenance                      test_run_manifest.py
#   +  the agent receives the prompt byte for byte (apptainer --env evaluates it)  test_prompt_integrity.sh
#   +  a submission's own serve.sh still finds final_model at evaluation time    test_serve_path_contract.sh
#
# All eight acceptance items are covered at the CPU/mock level. Not covered here, because they need weights, a
# network or a GPU: the dataset preparation itself, the live judge and throughput measurement, and a GPU smoke
# test of a baseline and a submission end to end. See the README for the exact commands and what blocks them.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
cd "${REPO_ROOT}" || exit 2

TESTS=(
    "test_budget_and_scoping.sh"
    "test_result_contract.py"
    "test_protocol.py"
    "test_task_set_orchestration.sh"
    "test_sandbox_boundary.py"
    "test_track_b_score.py"
    "test_run_manifest.py"
    "test_prompt_integrity.sh"
    "test_serve_path_contract.sh"
)

WANTED=("$@")
TOTAL_PASS=0
TOTAL_FAIL=0
FAILED_TESTS=()

want() {
    [ "${#WANTED[@]}" -eq 0 ] && return 0
    local name="$1" w
    for w in "${WANTED[@]}"; do
        [[ "${name}" == *"${w}"* ]] && return 0
    done
    return 1
}

for test in "${TESTS[@]}"; do
    want "${test}" || continue
    path="${HERE}/${test}"
    [ -f "${path}" ] || { echo "MISSING: ${path}" >&2; FAILED_TESTS+=("${test} (missing)"); continue; }

    echo "######################################################################"
    echo "### ${test}"
    echo "######################################################################"
    case "${test}" in
        *.py) out="$(python3 "${path}" 2>&1)" ;;
        *)    out="$(bash "${path}" 2>&1)" ;;
    esac
    status=$?
    # Keep the summary line and anything that failed; the per-assertion "ok" lines are only noise in a roll-up.
    echo "${out}" | grep -E '^(===|  FAIL|MISSING|Traceback|[A-Za-z]*Error)' || true

    summary="$(echo "${out}" | grep -oE '[0-9]+ passed, [0-9]+ failed' | tail -1)"
    if [ -n "${summary}" ]; then
        p="${summary%% passed*}"
        f="${summary##*, }"; f="${f%% failed*}"
        TOTAL_PASS=$(( TOTAL_PASS + p ))
        TOTAL_FAIL=$(( TOTAL_FAIL + f ))
    fi
    if [ "${status}" -ne 0 ]; then
        FAILED_TESTS+=("${test}")
        echo "--- ${test}: FAILED (exit ${status})"
    else
        echo "--- ${test}: ok"
    fi
    echo
done

echo "######################################################################"
echo "### suite total: ${TOTAL_PASS} assertions passed, ${TOTAL_FAIL} failed"
if [ "${#FAILED_TESTS[@]}" -gt 0 ]; then
    echo "### failing tests: ${FAILED_TESTS[*]}"
    exit 1
fi
echo "### all tests passed"
