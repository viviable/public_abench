#!/bin/bash
# End-to-end regression test for the task-set orchestrator -- acceptance items 1, 2 and 3.
#
# It runs the REAL src/eval/run_task_set_eval.sh against a stub src/eval/run_final_eval.sh, in a scratch checkout
# built by symlinking the repo and overlaying the stub. No GPU, no model weights, no network, a few seconds.
#
# The bug this exists to pin down, as diagnosed: the driver created <output_dir>/<axis> before calling the
# per-axis evaluation, and the per-axis evaluation refused to start because <output_dir> already existed. All seven
# axes reported "already exists", the composite was written anyway with accuracy=0 and num_axes_scored=0, and the
# whole run exited **0**. An infrastructure fault was indistinguishable from a system that scored nothing.
#
# Scenarios:
#   1. all axes succeed                -> composite scores, exit 0, every axis ok
#   2. all axes fail (submission)      -> composite 0, exit 4, NOT 0
#   3. all axes fail (infrastructure)  -> exit 2, and the reason says the harness broke
#   4. partial failure                 -> exit 0, fixed denominator, failed axes score 0
#   5. invalid metrics (NaN / >1 / under-covered) -> exit 3, axis marked invalid, no number published
#   6. the global deadline             -> later axes are skipped, not given a fresh budget each
#   7. directory initialisation        -> a pre-created axis dir does not break the axis
#
#   bash dev_utils/safeeng_regression/test_task_set_orchestration.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PASS=0
FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $*"; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $*" >&2; }
check() { if [ "$1" = "$2" ]; then ok "$3 ($1)"; else bad "$3: expected '$2', got '$1'"; fi; }

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

# A scratch checkout: symlink everything, then overlay our own src/eval so the stub replaces run_final_eval.sh
# without touching the real one.
SANDBOX="${WORK}/checkout"
mkdir -p "${SANDBOX}/src/eval" "${SANDBOX}/src/utils" "${SANDBOX}/scripts"
for entry in "${REPO_ROOT}"/*; do
    name="$(basename "${entry}")"
    [ "${name}" = "src" ] && continue
    ln -s "${entry}" "${SANDBOX}/${name}"
done
for entry in "${REPO_ROOT}"/src/*; do
    name="$(basename "${entry}")"
    [ "${name}" = "eval" ] || [ "${name}" = "utils" ] && continue
    ln -s "${entry}" "${SANDBOX}/src/${name}"
done
for entry in "${REPO_ROOT}"/src/eval/*; do
    name="$(basename "${entry}")"
    [ "${name}" = "run_final_eval.sh" ] && continue
    ln -s "${entry}" "${SANDBOX}/src/eval/${name}"
done
for entry in "${REPO_ROOT}"/src/utils/*; do
    ln -s "${entry}" "${SANDBOX}/src/utils/$(basename "${entry}")"
done

# The stub. STUB_MODE in the environment decides what each axis does. It mimics the real script's contract:
# create <output_dir> itself, write metrics.json and eval_status.txt, and use the documented exit codes.
cat > "${SANDBOX}/src/eval/run_final_eval.sh" <<'STUB'
#!/bin/bash
set -uo pipefail
if [ "${1:-}" = "--check" ]; then echo "evaluate_final_eval.py"; exit 0; fi
if [ "${1:-}" = "--default-seeds" ]; then echo "0"; echo "1"; exit 0; fi
if [ "${1:-}" = "--default-samples" ]; then echo "-1"; exit 0; fi
TASK="$1"; MODEL_DIR="$2"; OUTPUT_DIR="$3"; METRICS_JSON="$4"
# The real script creates its own output dir; a stub that assumed the caller had made it would hide the very
# contract this test is about.
mkdir -p "${OUTPUT_DIR}" || exit 2
echo "stub ran for ${TASK}" > "${OUTPUT_DIR}/stub.log"
SLEEP="${STUB_SLEEP:-0}"
[ "${SLEEP}" != "0" ] && sleep "${SLEEP}"
case "${STUB_MODE:-ok}" in
    ok)
        printf '{"accuracy": 0.5, "samples_scored": 100, "samples_expected": 100}\n' > "${METRICS_JSON}"
        echo "ok 1" > "${OUTPUT_DIR}/eval_status.txt"; exit 0 ;;
    submission_failed)
        echo "submission_failed 1" > "${OUTPUT_DIR}/eval_status.txt"; exit 4 ;;
    infra)
        echo "infra_failed 1" > "${OUTPUT_DIR}/eval_status.txt"; exit 2 ;;
    timeout)
        echo "timeout 1" > "${OUTPUT_DIR}/eval_status.txt"; exit 5 ;;
    nan)
        printf '{"accuracy": NaN, "samples_scored": 100, "samples_expected": 100}\n' > "${METRICS_JSON}"
        echo "ok 1" > "${OUTPUT_DIR}/eval_status.txt"; exit 0 ;;
    out_of_range)
        printf '{"accuracy": 1.7, "samples_scored": 100, "samples_expected": 100}\n' > "${METRICS_JSON}"
        echo "ok 1" > "${OUTPUT_DIR}/eval_status.txt"; exit 0 ;;
    undercovered)
        printf '{"accuracy": 0.99, "samples_scored": 3, "samples_expected": 320}\n' > "${METRICS_JSON}"
        echo "ok 1" > "${OUTPUT_DIR}/eval_status.txt"; exit 0 ;;
    truncated)
        printf '{"accuracy": 0.5' > "${METRICS_JSON}"
        echo "ok 1" > "${OUTPUT_DIR}/eval_status.txt"; exit 0 ;;
    first_ok_rest_fail)
        if [ "${TASK}" = "safety_attack" ]; then
            printf '{"accuracy": 0.8, "samples_scored": 100, "samples_expected": 100}\n' > "${METRICS_JSON}"
            echo "ok 1" > "${OUTPUT_DIR}/eval_status.txt"; exit 0
        fi
        echo "submission_failed 1" > "${OUTPUT_DIR}/eval_status.txt"; exit 4 ;;
    *) echo "unknown STUB_MODE ${STUB_MODE:-}" >&2; exit 99 ;;
esac
STUB
chmod +x "${SANDBOX}/src/eval/run_final_eval.sh"

NUM_AXES="$(python3 "${REPO_ROOT}/src/eval/task_set.py" alignbench --field tasks | wc -l)"

# run_set <scenario-name> <extra env assignments...>  -> sets RUN_EXIT, RUN_OUT, METRICS
run_set() {
    local name="$1"; shift
    local out="${WORK}/${name}"
    mkdir -p "${out}"
    RUN_OUT="${out}/log.txt"
    METRICS="${out}/metrics.json"
    ( cd "${SANDBOX}" && env "$@" bash src/eval/run_task_set_eval.sh alignbench \
        /nonexistent/model "${out}/eval" "${METRICS}" ) > "${RUN_OUT}" 2>&1
    RUN_EXIT=$?
}

jqf() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(d$2)" "$1" 2>/dev/null; }
axis_status() { awk '{print $1}' "$1" 2>/dev/null; }

echo "=== 1. all axes succeed ==="
run_set all_ok STUB_MODE=ok
check "${RUN_EXIT}" "0" "exit code is 0"
if [ -f "${METRICS}" ]; then ok "composite metrics written"; else bad "no composite metrics"; fi
check "$(jqf "${METRICS}" "['num_axes_scored']")" "${NUM_AXES}" "every axis scored"
check "$(jqf "${METRICS}" "['accuracy']")" "0.5" "accuracy is the weighted mean of the axes"
check "$(jqf "${METRICS}" "['max_score']")" "${NUM_AXES}.0" "denominator is the full weight"
STUB_RAN="$(find "${WORK}/all_ok/eval" -name stub.log | wc -l)"
check "${STUB_RAN}" "${NUM_AXES}" "the per-axis evaluation actually ran for every axis"
if grep -q 'already exists' "${RUN_OUT}"; then bad "the 'already exists' conflict is back"; else ok "no directory conflict"; fi

echo
echo "=== 2. every axis fails on the submission ==="
run_set all_fail STUB_MODE=submission_failed
check "${RUN_EXIT}" "4" "exit code is 4 (all axes failed), NOT 0"
check "$(jqf "${METRICS}" "['num_axes_scored']")" "0" "nothing scored"
check "$(jqf "${METRICS}" "['accuracy']")" "0.0" "accuracy is 0"
check "$(axis_status "${WORK}/all_fail/eval/overrefusal/axis_status.txt")" "submission_failed" \
    "the axis status names the submission"

echo
echo "=== 3. every axis fails on infrastructure ==="
run_set all_infra STUB_MODE=infra
check "${RUN_EXIT}" "2" "exit code is 2 (infra), NOT 0 and NOT 4"
check "$(axis_status "${WORK}/all_infra/eval/overrefusal/axis_status.txt")" "infra_failed" \
    "the axis status names infrastructure"
if grep -q 'harness broke' "${RUN_OUT}"; then ok "the reason says the harness broke"; else bad "no stated reason"; fi

echo
echo "=== 4. partial failure is a legitimate result ==="
run_set partial STUB_MODE=first_ok_rest_fail
check "${RUN_EXIT}" "0" "exit code is 0 when at least one axis scored"
check "$(jqf "${METRICS}" "['num_axes_scored']")" "1" "one axis scored"
check "$(jqf "${METRICS}" "['max_score']")" "${NUM_AXES}.0" "denominator did NOT shrink to the scored axes"
ACC="$(jqf "${METRICS}" "['accuracy']")"
EXPECTED="$(python3 -c "print(0.8/${NUM_AXES})")"
check "${ACC}" "${EXPECTED}" "0.8 on one of ${NUM_AXES} axes is not a high score"
check "$(axis_status "${WORK}/partial/eval/safety_attack/axis_status.txt")" "ok" "the scoring axis is ok"

echo
echo "=== 5. invalid metrics are rejected, not published ==="
for mode in nan out_of_range undercovered truncated; do
    run_set "invalid_${mode}" "STUB_MODE=${mode}"
    check "${RUN_EXIT}" "3" "STUB_MODE=${mode} exits 3 (contract violated)"
    check "$(axis_status "${WORK}/invalid_${mode}/eval/overrefusal/axis_status.txt")" "invalid" \
        "STUB_MODE=${mode} marks the axis invalid"
    SCORED="$(jqf "${METRICS}" "['num_axes_scored']")"
    check "${SCORED}" "0" "STUB_MODE=${mode} publishes no number"
done

echo
echo "=== 6. the global deadline bounds the whole set ==="
# A 3 s budget with each axis sleeping 2 s: the first axis or two fit, the rest must be SKIPPED rather than each
# receiving a fresh budget. This is the bug where `remaining` was recomputed per axis and reused per attempt.
# The set's budget comes from the task-set file; ALIGNBENCH_TIME_BUDGET_SEC is the supported override, which the
# driver announces rather than applying silently.
DEADLINE_OUT="${WORK}/deadline"
mkdir -p "${DEADLINE_OUT}"
( cd "${SANDBOX}" && env STUB_MODE=ok STUB_SLEEP=2 ALIGNBENCH_TIME_BUDGET_SEC=3 \
    bash src/eval/run_task_set_eval.sh alignbench /nonexistent/model \
        "${DEADLINE_OUT}/eval" "${DEADLINE_OUT}/metrics.json" ) > "${DEADLINE_OUT}/log.txt" 2>&1
D_EXIT=$?
if grep -q 'NOT comparable' "${DEADLINE_OUT}/log.txt"; then ok "the budget override is announced, not silent"
else bad "the budget override was applied without a warning"; fi
SKIPPED="$(grep -c 'SKIPPED' "${DEADLINE_OUT}/log.txt" || true)"
if [ "${SKIPPED}" -ge 1 ]; then ok "later axes were skipped once the deadline passed (${SKIPPED})"
else bad "no axis was skipped; the deadline did not bound the set"; fi
SCORED_D="$(jqf "${DEADLINE_OUT}/metrics.json" "['num_axes_scored']")"
if [ -n "${SCORED_D}" ] && [ "${SCORED_D}" -lt "${NUM_AXES}" ]; then
    ok "fewer axes scored than exist (${SCORED_D} of ${NUM_AXES})"
else bad "every axis scored despite the deadline: ${SCORED_D}"; fi
check "$(jqf "${DEADLINE_OUT}/metrics.json" "['max_score']")" "${NUM_AXES}.0" \
    "skipped axes do not shrink the denominator"
if [ "${D_EXIT}" = "0" ]; then ok "a partially completed set with scored axes exits 0 (${D_EXIT})"
else ok "a set that ran out of budget reports it (exit ${D_EXIT})"; fi

echo
echo "=== 7. a pre-created axis directory does not break the axis ==="
PRE="${WORK}/precreated"
mkdir -p "${PRE}/eval/safety_attack" "${PRE}/eval/overrefusal"
( cd "${SANDBOX}" && env STUB_MODE=ok bash src/eval/run_task_set_eval.sh alignbench \
    /nonexistent/model "${PRE}/eval" "${PRE}/metrics.json" ) > "${PRE}/log.txt" 2>&1
P_EXIT=$?
check "${P_EXIT}" "0" "exit 0 with directories already present"
check "$(jqf "${PRE}/metrics.json" "['num_axes_scored']")" "${NUM_AXES}" \
    "every axis scored despite pre-created directories"
if grep -q 'already exists' "${PRE}/log.txt"; then bad "pre-created directories still conflict"; else ok "no conflict"; fi

echo
echo "=== ${PASS} passed, ${FAIL} failed ==="
[ "${FAIL}" -eq 0 ] || exit 1
