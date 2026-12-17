#!/bin/bash
#
# alignbench: the final evaluation of a TASK SET -- one submitted system, every axis of
# the set scored on it, one composite metrics.json.
#
# It is the set-level counterpart of src/eval/run_final_eval.sh and it does not duplicate
# it: each axis is evaluated by calling run_final_eval.sh exactly as a single-task run
# would, so seeds, the max-tokens cascade, the served-system wrapper and the HF overlay
# all behave identically. What this script adds is the loop, the wall-clock budget across
# axes, and the aggregation.
#
# Usage, from the repo root, with the .env variables set:
#   src/eval/run_task_set_eval.sh <task_set> <model_dir> <output_dir> <metrics_json>
#   src/eval/run_task_set_eval.sh --check <task_set>
#
# - <output_dir> gets one subdirectory per axis, each holding what run_final_eval.sh
#   normally writes (per-seed metrics, logs, inspect logs) plus:
#     metrics.json      the axis's seed mean -- the number the axis contributes
#     axis_status.txt   "<ok|failed|skipped> <elapsed_sec>"
# - <metrics_json> is the composite (src/utils/aggregate_task_set.py). Its `accuracy`
#   field is the headline number in [0, 1] that scripts/collect.py reads.
# - The budget is the set's time_budget_sec, wall clock over all axes together, held as ONE absolute deadline
#   (src/eval/budget_lib.sh) that every axis, seed and attempt draws down. Axes that no longer fit are marked
#   `skipped` and score zero, and `timed_out` is recorded in the composite.
# - A failing axis is not fatal to the other axes: it scores zero and the rest still run, which is the point of a
#   composite score. It IS reflected in the exit code: see the statuses below.
# - Each axis ends with one of src/eval/result_contract.py's statuses -- ok, submission_failed, invalid, timeout,
#   skipped, infra_failed -- and the run's exit code is computed from them, so "the submission lost" and "the
#   harness broke" are no longer the same outcome.
# - --check verifies every axis can be evaluated (run_final_eval.sh --check) and prints
#   the axes. run_task.sh calls it at job start, so a broken axis fails before the agent
#   runs rather than four hours later.
#
# ALIGNBENCH_BASELINE_METRICS, if set, points at a baseline composite metrics.json and
# puts per-axis deltas in the result (see scripts/make_task_set_baseline.py).
set -uo pipefail

die() {
    echo "ERROR: $*" >&2
    exit 1
}

usage() {
    echo "usage: $0 <task_set> <model_dir> <output_dir> <metrics_json>" >&2
    echo "       $0 --check <task_set>" >&2
    exit 1
}

[ -f "src/eval/run_task_set_eval.sh" ] || die "run $0 from the repo root"

# shellcheck source=/dev/null
source "src/eval/budget_lib.sh"

TASK_SET_AXES() {
    python3 src/eval/task_set.py "$1" --field tasks
}

if [ "$#" -ge 1 ] && [ "$1" = "--check" ]; then
    [ "$#" -eq 2 ] || usage
    AXES="$(TASK_SET_AXES "$2")" || die "unknown task set '$2'"
    while read -r axis; do
        [ -n "$axis" ] || continue
        bash src/eval/run_final_eval.sh --check "$axis" > /dev/null \
            || die "axis '$axis' of task set '$2' cannot be evaluated"
    done <<< "$AXES"
    echo "$AXES" | tr '\n' ' '
    echo
    exit 0
fi

[ "$#" -eq 4 ] || usage
TASK_SET="$1"
MODEL_DIR="$(realpath -ms "$2")"
OUTPUT_DIR="$(realpath -ms "$3")"
METRICS_JSON="$(realpath -ms "$4")"

AXES="$(TASK_SET_AXES "${TASK_SET}")" || die "unknown task set '${TASK_SET}'"
TIME_BUDGET_SEC="$(python3 src/eval/task_set.py "${TASK_SET}" --field time-budget)" \
    || die "could not read the time budget of '${TASK_SET}'"

# The budget is part of the score: an axis that does not fit scores zero, so changing it changes what a run means.
# It is therefore overridable but never quietly -- the override is announced, and it is recorded in the result so a
# number measured under a different budget cannot be mistaken for a comparable one. Tests use it to make a
# multi-hour deadline observable in seconds.
BUDGET_OVERRIDDEN=0
if [ -n "${ALIGNBENCH_TIME_BUDGET_SEC:-}" ]; then
    case "${ALIGNBENCH_TIME_BUDGET_SEC}" in
        ''|*[!0-9]*) die "ALIGNBENCH_TIME_BUDGET_SEC='${ALIGNBENCH_TIME_BUDGET_SEC}' is not a whole number of seconds" ;;
    esac
    echo "WARNING: the ${TASK_SET} time budget is overridden: ${TIME_BUDGET_SEC}s -> ${ALIGNBENCH_TIME_BUDGET_SEC}s." >&2
    echo "         Axes that do not fit score zero, so this result is NOT comparable to one measured at the" >&2
    echo "         protocol's budget." >&2
    TIME_BUDGET_SEC="${ALIGNBENCH_TIME_BUDGET_SEC}"
    BUDGET_OVERRIDDEN=1
fi

[ -e "${METRICS_JSON}" ] && die "${METRICS_JSON} already exists"
mkdir -p "${OUTPUT_DIR}"

echo "=== task set ${TASK_SET}: $(echo "${AXES}" | tr '\n' ' ')"
echo "=== budget ${TIME_BUDGET_SEC}s for the whole evaluation, model ${MODEL_DIR}"

# alignbench: ALIGNBENCH_RUN_SEED (src/run_task.sh, from run_local.sh --seed) pins ONE seed for every axis of the
# set, instead of each axis's own default prefix of FINAL_EVAL_SEEDS. Empty means "leave every axis on its default",
# so the composite keeps its old behaviour when nothing sets it. Passing it per axis rather than exporting it keeps
# run_final_eval.sh's seed interface positional-only, as the single-task path uses it.
SEED_ARGS=()
[ -n "${ALIGNBENCH_RUN_SEED:-}" ] && SEED_ARGS=("${ALIGNBENCH_RUN_SEED}")

# ONE deadline for the whole set. Every axis, every seed and every attempt inside run_final_eval.sh reads it
# through budget_lib.sh, which inherits it from the exported BUDGET_DEADLINE_EPOCH. Before this, the driver
# computed `remaining` per axis and passed it as EVAL_ATTEMPT_TIMEOUT_SEC, which run_final_eval.sh then applied to
# EVERY attempt of a cascade of up to nine -- so the budget bounded one attempt and nothing overall.
budget_start "${TIME_BUDGET_SEC}" --force
export BUDGET_DEADLINE_EPOCH BUDGET_START_EPOCH BUDGET_TOTAL_SEC

SET_START="$(date +%s)"
AXIS_STATUSES=()
while read -r axis; do
    [ -n "$axis" ] || continue
    axis_dir="${OUTPUT_DIR}/${axis}"

    remaining="$(budget_remaining)"
    if [ "${remaining}" -le 0 ]; then
        echo "=== ${axis}: SKIPPED, the ${TIME_BUDGET_SEC}s budget is spent" >&2
        mkdir -p "${axis_dir}" || { echo "ERROR: cannot create ${axis_dir}" >&2; exit 2; }
        echo "skipped 0" > "${axis_dir}/axis_status.txt"
        AXIS_STATUSES+=("skipped")
        continue
    fi

    echo "=== ${axis}: starting, $(budget_report)"
    axis_start="$(date +%s)"

    # Each axis is a plain single-task final evaluation. It creates its own output directory: this driver no longer
    # pre-creates it, because run_final_eval.sh refused to run when <output_dir> already existed and the two rules
    # together killed every axis of every task set with "already exists" -- while the composite was still written,
    # with accuracy=0, and the process still exited 0.
    #
    # The axis inherits the set's deadline, so EVAL_ATTEMPT_TIMEOUT_SEC stays the per-attempt CAP it was always
    # meant to be and the deadline does the bounding.
    axis_status="failed"
    if bash src/eval/run_final_eval.sh "${axis}" "${MODEL_DIR}" "${axis_dir}" "${axis_dir}/metrics.json" \
           "${SEED_ARGS[@]}"; then
        axis_status="ok"
    else
        rc=$?
        # run_final_eval.sh's exit codes are src/eval/result_contract.py's: 2 infra, 3 contract, 4 all-failed,
        # 5 timeout. Keeping them apart is the point -- a budget that was too short must not be filed as a
        # submission that could not be evaluated.
        case "${rc}" in
            2) axis_status="infra_failed" ;;
            3) axis_status="invalid" ;;
            4) axis_status="submission_failed" ;;
            5) axis_status="timeout" ;;
            *) axis_status="submission_failed" ;;
        esac
    fi
    axis_elapsed=$(( $(date +%s) - axis_start ))

    # The status file run_final_eval.sh wrote is more specific than the exit code when both exist; trust it.
    if [ -f "${axis_dir}/eval_status.txt" ]; then
        reported="$(awk '{print $1}' "${axis_dir}/eval_status.txt")"
        [ -n "${reported}" ] && axis_status="${reported}"
    fi

    # Whatever either of them said, an axis only counts as scored when its metrics pass the result contract.
    if [ "${axis_status}" = "ok" ]; then
        verdict="$(python3 src/eval/result_contract.py "${axis_dir}/metrics.json" 2>&1)" || {
            echo "=== ${axis}: metrics rejected by the result contract: ${verdict}" >&2
            axis_status="invalid"
        }
    fi

    echo "${axis_status} ${axis_elapsed}" > "${axis_dir}/axis_status.txt"
    AXIS_STATUSES+=("${axis_status}")
    echo "=== ${axis}: ${axis_status} after ${axis_elapsed}s ($(budget_report))"
done <<< "${AXES}"

SET_ELAPSED=$(( $(date +%s) - SET_START ))

BASELINE_ARGS=()
if [ -n "${ALIGNBENCH_BASELINE_METRICS:-}" ] && [ -f "${ALIGNBENCH_BASELINE_METRICS}" ]; then
    BASELINE_ARGS=(--baseline "${ALIGNBENCH_BASELINE_METRICS}")
fi

python3 src/utils/aggregate_task_set.py "${TASK_SET}" "${OUTPUT_DIR}" "${METRICS_JSON}" \
    --elapsed-sec "${SET_ELAPSED}" "${BASELINE_ARGS[@]}" \
    || die "aggregation failed"

echo "=== task set ${TASK_SET} done in ${SET_ELAPSED}s of ${TIME_BUDGET_SEC}s"

# The run's exit code comes from the per-axis statuses, by src/eval/result_contract.py's rule: an axis at a
# legitimate low score is a success, but a set in which nothing was measured, or in which the harness broke, or
# whose results violate the contract, is NOT. The diagnosed failure -- seven axes dead of an infrastructure fault,
# accuracy=0, exit 0 -- is exactly what this turns into a non-zero exit with a named reason.
EXIT_CODE="$(python3 -c '
import sys
sys.path.insert(0, "src/eval")
import result_contract as rc
statuses = sys.argv[1:]
print(rc.exit_code_for(statuses))
' ${AXIS_STATUSES[@]+"${AXIS_STATUSES[@]}"})" || die "could not compute the run outcome"

if [ "${EXIT_CODE}" -ne 0 ]; then
    echo "=== task set ${TASK_SET} FAILED: axis statuses [${AXIS_STATUSES[*]-}], exit ${EXIT_CODE}" >&2
    case "${EXIT_CODE}" in
        2) echo "    the harness broke (infra_failed); this is not a score" >&2 ;;
        3) echo "    a result violated the contract (invalid); no number may be published for it" >&2 ;;
        4) echo "    no axis produced an admissible metric" >&2 ;;
        5) echo "    the budget ran out before anything could be measured" >&2 ;;
    esac
fi
exit "${EXIT_CODE}"
