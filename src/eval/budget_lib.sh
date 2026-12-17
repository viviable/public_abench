#!/bin/bash
# One deadline for a whole evaluation, and a cleanup that only touches this run.
#
# Sourced by src/eval/run_task_set_eval.sh and src/eval/run_final_eval.sh so that the
# task-set driver, the per-seed cascade and each attempt all read the SAME remaining
# budget. Two bugs made that necessary; both were found by running the orchestrator.
#
# --- Bug 1: a budget that multiple retries each spent in full -----------------------
#
# run_task_set_eval.sh computed `remaining` once per axis and passed it as
# EVAL_ATTEMPT_TIMEOUT_SEC. run_final_eval.sh then applied that value to EVERY attempt of
# its retry cascade -- three stages with 4, 3 and 2 retries, so up to nine attempts, each
# allowed the whole remaining budget. A set with a 14400 s budget could therefore spend
# 14400 s on attempt 1, another 14400 s on attempt 2, and so on: the number bounded one
# attempt and bounded nothing overall. With several axes behind it, "the budget" was a
# suggestion.
#
# Here there is a single absolute deadline, set once (`budget_start`) and read by
# everything (`budget_remaining`). An attempt's timeout is the smaller of its own cap and
# what is actually left, so the clock only ever runs down. A retry that starts with 12 s
# left gets 12 s, not the axis's original allowance.
#
# --- Bug 2: cleanup that killed other people's work ---------------------------------
#
# Upstream ran, before each attempt:
#     nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9
# which SIGKILLs every GPU process on the machine. alignbench narrowed it to the current
# uid and to CUDA_VISIBLE_DEVICES, which stops it killing other users -- but not other
# runs of the same user on the same GPU, and on this shared box that is the common case:
# two baselines on GPU 0 would kill each other, and a 320-sample evaluation did die with
# exit 137 and no visible cause while this was being built.
#
# The replacement does not consult nvidia-smi at all. Every process this run starts is
# placed in this run's own process group (`budget_run_in_own_pgid`), and cleanup signals
# that group and nothing else. Whose GPU a process is using stops being the question --
# "did this run start it" is the question, and it is answerable exactly.
#
# Usage:
#   source src/eval/budget_lib.sh
#   budget_start 14400                 # absolute deadline, once per run
#   budget_remaining                   # seconds left, never negative
#   budget_expired && ...              # true when nothing is left
#   budget_attempt_timeout 1800        # min(1800, remaining); empty when nothing is left
#   budget_run_in_own_pgid cmd...      # run cmd in this run's process group
#   budget_kill_own_tree               # TERM then KILL this run's group, nothing else
#   budget_report                      # "<elapsed> <remaining> <budget>" for logs

# Guard against double-sourcing: the deadline must not be reset by a second source.
if [ -n "${_BUDGET_LIB_SOURCED:-}" ]; then
    return 0 2>/dev/null || true
fi
_BUDGET_LIB_SOURCED=1

# Absolute epoch second at which the budget is gone. Exported so a child bash (the
# cascade runs its attempts in `bash -c`) inherits the same deadline instead of starting
# a fresh clock -- which is precisely how bug 1 worked.
BUDGET_DEADLINE_EPOCH="${BUDGET_DEADLINE_EPOCH:-}"
BUDGET_TOTAL_SEC="${BUDGET_TOTAL_SEC:-}"
BUDGET_START_EPOCH="${BUDGET_START_EPOCH:-}"
export BUDGET_DEADLINE_EPOCH BUDGET_TOTAL_SEC BUDGET_START_EPOCH

# budget_start <seconds> [--force]
# Sets the deadline. Idempotent on purpose: sourcing this in a child process or calling it
# again in a nested script must NOT extend the budget. --force is for a genuinely new run
# inside the same shell (the regression tests use it).
budget_start() {
    local seconds="$1"
    local force="${2:-}"
    if [ -n "${BUDGET_DEADLINE_EPOCH}" ] && [ "${force}" != "--force" ]; then
        return 0
    fi
    case "${seconds}" in
        ''|*[!0-9]*) echo "budget_start: '${seconds}' is not a whole number of seconds" >&2; return 2 ;;
    esac
    BUDGET_START_EPOCH="$(date +%s)"
    BUDGET_TOTAL_SEC="${seconds}"
    BUDGET_DEADLINE_EPOCH=$(( BUDGET_START_EPOCH + seconds ))
    export BUDGET_START_EPOCH BUDGET_TOTAL_SEC BUDGET_DEADLINE_EPOCH
}

# Seconds until the deadline, floored at 0. With no deadline set, prints the empty string,
# which callers read as "unbounded" -- a script that forgot budget_start must not silently
# behave as if the budget were already spent.
budget_remaining() {
    [ -n "${BUDGET_DEADLINE_EPOCH}" ] || { echo ""; return 0; }
    local left=$(( BUDGET_DEADLINE_EPOCH - $(date +%s) ))
    [ "${left}" -lt 0 ] && left=0
    echo "${left}"
}

budget_elapsed() {
    [ -n "${BUDGET_START_EPOCH}" ] || { echo ""; return 0; }
    echo $(( $(date +%s) - BUDGET_START_EPOCH ))
}

# True (exit 0) when a deadline is set and nothing is left.
budget_expired() {
    local left
    left="$(budget_remaining)"
    [ -n "${left}" ] && [ "${left}" -le 0 ]
}

# budget_attempt_timeout <cap_seconds>
# The timeout one attempt may use: min(cap, remaining). Prints nothing when the budget is
# spent, so the caller can tell "no time left" from "a very short slice" instead of
# launching an attempt with a 0 s timeout that dies instantly and burns a retry.
budget_attempt_timeout() {
    local cap="$1"
    local left
    left="$(budget_remaining)"
    if [ -z "${left}" ]; then
        echo "${cap}"
        return 0
    fi
    if [ "${left}" -le 0 ]; then
        echo ""
        return 1
    fi
    if [ "${left}" -lt "${cap}" ]; then
        echo "${left}"
    else
        echo "${cap}"
    fi
}

# budget_min <a> <b> -- small helper, kept so callers do not re-derive arithmetic.
budget_min() {
    [ "$1" -lt "$2" ] && echo "$1" || echo "$2"
}

# ----------------------------------------------------------------- process scoping ---

# The process group every child of this run belongs to. Set on first use. `set -m`
# (job control) makes bash put a background job in its own group; we record that group so
# cleanup can signal it as a unit.
BUDGET_RUN_PGID="${BUDGET_RUN_PGID:-}"
export BUDGET_RUN_PGID

BUDGET_RUN_PID="${BUDGET_RUN_PID:-}"
export BUDGET_RUN_PID

# budget_launch_in_own_pgid <command...>
# Starts the command in a NEW process group and returns immediately, having recorded the
# group in BUDGET_RUN_PGID and the pid in BUDGET_RUN_PID. Everything the command spawns
# inherits the group, which is what makes `budget_kill_own_tree` exact: no pid scanning,
# no "is this one mine" guesswork, and nothing belonging to another run can be in the set.
#
# Launch and wait are deliberately separate calls. A single function that did both could
# only be used synchronously -- and a caller that backgrounded it (`budget_run_... &`)
# would run it in a subshell, where the assignment to BUDGET_RUN_PGID is invisible to the
# parent. The first version of this file had exactly that bug: the pgid came back empty
# and cleanup silently degraded to a no-op, which is the worst possible failure for a
# function whose whole job is to bound what gets killed.
budget_launch_in_own_pgid() {
    if ! command -v setsid >/dev/null 2>&1; then
        echo "ERROR: setsid not found, so a new process group cannot be created." >&2
        echo "       Refusing to run unscoped: cleanup could not be limited to this run." >&2
        return 2
    fi
    setsid "$@" &
    BUDGET_RUN_PID=$!
    # The child is a session leader, so its pgid equals its pid. Read it back rather than
    # assuming, so a kernel or setsid that behaved differently is caught here and not by
    # a cleanup that signals the wrong group.
    local observed
    observed="$(ps -o pgid= -p "${BUDGET_RUN_PID}" 2>/dev/null | tr -d ' ')"
    if [ -n "${observed}" ]; then
        BUDGET_RUN_PGID="${observed}"
    else
        # The child may already have exited; its pgid was its pid.
        BUDGET_RUN_PGID="${BUDGET_RUN_PID}"
    fi
    if [ "${BUDGET_RUN_PGID}" = "$$" ]; then
        echo "ERROR: the launched process shares this shell's process group (${BUDGET_RUN_PGID})." >&2
        echo "       Killing that group would kill this orchestrator. Refusing." >&2
        BUDGET_RUN_PGID=""
        return 2
    fi
    export BUDGET_RUN_PID BUDGET_RUN_PGID
    return 0
}

# budget_wait_run -- wait for the process budget_launch_in_own_pgid started, return its
# status, and clear the recorded group.
budget_wait_run() {
    local status=0
    [ -n "${BUDGET_RUN_PID}" ] || return 0
    wait "${BUDGET_RUN_PID}" || status=$?
    BUDGET_RUN_PID=""
    BUDGET_RUN_PGID=""
    export BUDGET_RUN_PID BUDGET_RUN_PGID
    return "${status}"
}

# budget_run_in_own_pgid <command...>
# Launch + wait, for the synchronous case. Never background this call: use
# budget_launch_in_own_pgid directly if you need to keep working while it runs.
budget_run_in_own_pgid() {
    budget_launch_in_own_pgid "$@" || return $?
    budget_wait_run
}

# budget_kill_own_tree [signal_wait_sec]
# TERM this run's process group, wait, then KILL whatever is still there. Touches nothing
# outside the group, so a concurrent run of the same user on the same GPU is unaffected.
budget_kill_own_tree() {
    local grace="${1:-10}"
    [ -n "${BUDGET_RUN_PGID}" ] || return 0
    # Negative pid = the process group. `|| true` everywhere: this is called from cleanup
    # paths, and a signal to an already-dead group returns non-zero, which under `set -e`
    # has already once turned a successful evaluation into a reported failure.
    kill -TERM "-${BUDGET_RUN_PGID}" 2>/dev/null || true
    local waited=0
    while [ "${waited}" -lt "${grace}" ]; do
        kill -0 "-${BUDGET_RUN_PGID}" 2>/dev/null || return 0
        sleep 1
        waited=$(( waited + 1 ))
    done
    kill -KILL "-${BUDGET_RUN_PGID}" 2>/dev/null || true
    return 0
}

# budget_report -- "<elapsed>s used, <remaining>s left of <total>s" for a log line.
budget_report() {
    local elapsed remaining
    elapsed="$(budget_elapsed)"
    remaining="$(budget_remaining)"
    if [ -z "${remaining}" ]; then
        echo "no deadline set"
    else
        echo "${elapsed}s used, ${remaining}s left of ${BUDGET_TOTAL_SEC}s"
    fi
}
