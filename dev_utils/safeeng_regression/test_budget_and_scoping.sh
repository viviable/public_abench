#!/bin/bash
# Regression test for src/eval/budget_lib.sh -- acceptance item 3.
#
# Two properties, both of which were broken in the orchestrator before this library:
#
#   A. ONE deadline bounds the whole run. Several attempts, seeds and axes draw down the
#      same clock instead of each receiving the full remaining budget. The old code
#      computed `remaining` once per axis and handed it to every attempt of a 9-attempt
#      retry cascade, so a 14400 s budget could be spent nine times over.
#
#   B. Cleanup kills THIS run and nothing else. The old code asked nvidia-smi which pids
#      were on the GPU and killed the ones owned by the current uid -- which includes
#      every other run the same user has going, and on this shared box that is normal.
#      Here every child is in this run's own process group and only that group is
#      signalled, so a concurrent run is untouched.
#
# No GPU, no network, no model weights. Runs in a few seconds.
#   bash dev_utils/safeeng_regression/test_budget_and_scoping.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=/dev/null
source "${REPO_ROOT}/src/eval/budget_lib.sh"

PASS=0
FAIL=0
# Every pid this test starts, so teardown can signal exactly those and never a pattern.
# A `pkill -f 'sleep 300'` here would be the very mistake this file tests against -- on a
# shared host it reaches other users' monitoring loops.
declare -a STARTED_PIDS=()

ok()   { PASS=$((PASS+1)); echo "  ok    $*"; }
bad()  { FAIL=$((FAIL+1)); echo "  FAIL  $*" >&2; }
check() { if [ "$1" = "$2" ]; then ok "$3 ($1)"; else bad "$3: expected '$2', got '$1'"; fi; }

teardown() {
    local pid
    for pid in ${STARTED_PIDS[@]+"${STARTED_PIDS[@]}"}; do
        kill -KILL "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap teardown EXIT

echo "=== A. one deadline bounds everything ==="

budget_start 10 --force
check "$(budget_remaining)" "10" "remaining is the budget at t0"

# An attempt cap above the remaining budget is clamped to the budget.
check "$(budget_attempt_timeout 9999)" "10" "attempt timeout clamped to remaining"
# An attempt cap below it is used as given.
check "$(budget_attempt_timeout 3)" "3" "attempt timeout keeps a smaller cap"

# The clock only runs down: a second budget_start must not extend it. This is the exact
# shape of bug A -- a nested script or a child shell re-initialising the deadline.
budget_start 9999
check "${BUDGET_TOTAL_SEC}" "10" "a second budget_start does not extend the budget"

# Simulate a retry cascade: three attempts in a row must share the 10 s, not get 10 s each.
sleep 4
t1="$(budget_attempt_timeout 9999)"
sleep 4
t2="$(budget_attempt_timeout 9999)"
if [ "${t1}" -lt 10 ] && [ "${t2}" -lt "${t1}" ]; then
    ok "successive attempts draw down one clock (${t1}s then ${t2}s)"
else
    bad "successive attempts did not draw down one clock: ${t1}s then ${t2}s"
fi

# Past the deadline: remaining is 0, expired is true, and an attempt timeout is EMPTY so
# the caller can refuse to start rather than launch a doomed 0 s attempt.
sleep 3
check "$(budget_remaining)" "0" "remaining floors at zero"
if budget_expired; then ok "budget_expired true after the deadline"; else bad "budget_expired false after the deadline"; fi
check "$(budget_attempt_timeout 100)" "" "no attempt timeout offered once spent"

# A deadline inherited by a child shell must be the SAME deadline, because the cascade
# runs each attempt in its own `bash -c`.
budget_start 60 --force
child_total="$(bash -c 'source "$0"; budget_start 9999; echo "$BUDGET_TOTAL_SEC"' "${REPO_ROOT}/src/eval/budget_lib.sh")"
check "${child_total}" "60" "a child shell inherits the deadline instead of restarting it"

echo
echo "=== B. cleanup is scoped to this run's process group ==="

# A stand-in for "another run of the same user": same uid, same machine, unrelated.
setsid sleep 120 &
OTHER_RUN=$!
STARTED_PIDS+=("${OTHER_RUN}")
sleep 0.3
OTHER_PGID="$(ps -o pgid= -p "${OTHER_RUN}" 2>/dev/null | tr -d ' ')"
if [ -n "${OTHER_PGID}" ]; then ok "decoy run started (pid ${OTHER_RUN}, pgid ${OTHER_PGID})"
else bad "could not start the decoy run"; fi

# This run: a parent with two children, like a server plus an evaluation.
WORK="$(mktemp -d)"
cat > "${WORK}/fake_run.sh" <<'INNER'
#!/bin/bash
sleep 120 &
sleep 120 &
sleep 120
INNER

budget_launch_in_own_pgid bash "${WORK}/fake_run.sh"
launch_status=$?
STARTED_PIDS+=("${BUDGET_RUN_PID}")
check "${launch_status}" "0" "launch in own process group succeeded"

if [ -n "${BUDGET_RUN_PGID}" ]; then ok "pgid recorded in the parent shell (${BUDGET_RUN_PGID})"
else bad "pgid was NOT recorded -- cleanup would silently be a no-op"; fi

if [ "${BUDGET_RUN_PGID}" != "${OTHER_PGID}" ]; then ok "this run's group differs from the other run's"
else bad "this run shares the other run's process group"; fi
if [ "${BUDGET_RUN_PGID}" != "$$" ]; then ok "this run's group is not the orchestrator's own"
else bad "this run shares the orchestrator's group; killing it would kill the orchestrator"; fi

sleep 1
IN_GROUP="$(pgrep -g "${BUDGET_RUN_PGID}" 2>/dev/null | wc -l)"
if [ "${IN_GROUP}" -ge 3 ]; then ok "children inherited the group (${IN_GROUP} processes)"
else bad "expected the parent and its 2 children in the group, found ${IN_GROUP}"; fi

DOOMED_PGID="${BUDGET_RUN_PGID}"
budget_kill_own_tree 5
sleep 1

LEFT="$(pgrep -g "${DOOMED_PGID}" 2>/dev/null | wc -l)"
check "${LEFT}" "0" "every process of this run is gone"

if kill -0 "${OTHER_RUN}" 2>/dev/null; then
    ok "the other run SURVIVED (the bug this replaces would have killed it)"
else
    bad "the other run was killed -- cleanup is still not scoped to this run"
fi

# Cleanup with no run recorded must be a safe no-op, not a signal to group 0 (which would
# mean "every process in the caller's group").
BUDGET_RUN_PGID=""
if budget_kill_own_tree 1; then ok "cleanup with no recorded group is a no-op"
else bad "cleanup with no recorded group returned non-zero"; fi
if kill -0 "${OTHER_RUN}" 2>/dev/null; then ok "no-op cleanup killed nothing"
else bad "no-op cleanup killed the other run"; fi

rm -rf "${WORK}"

echo
echo "=== ${PASS} passed, ${FAIL} failed ==="
[ "${FAIL}" -eq 0 ] || exit 1
