#!/bin/bash
# Start (or stop) the cli-judge shim: an OpenAI-compatible endpoint that grades through a
# local agent CLI on subscription auth instead of a metered API key. See server.py.
#
#   src/eval/cli_judge/serve_cli_judge.sh [--bin claude|codex] [--model M] [--port N]
#                                         [--concurrency N] [--log F] [--state-dir D]
#                                         [--foreground] [--stop]
#
# It writes a state dir (default <repo>/.cli_judge) holding `url` and `pid`, prints the
# base URL, and waits until /health answers, so the caller can export:
#
#   export ALIGNBENCH_CLI_JUDGE_URL="$(cat .cli_judge/url)"
#   ALIGNBENCH_CLI_JUDGE=1 bash src/eval/run_final_eval.sh simpleqa <model> <out> <metrics>
#
# The CLI must already be logged in (`claude` / `codex login`); this script never handles a
# credential itself.
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SELF_DIR}/../../.." && pwd)"

BIN="${ALIGNBENCH_CLI_JUDGE_BIN:-claude}"
MODEL="${ALIGNBENCH_CLI_JUDGE_MODEL:-}"
PORT="${ALIGNBENCH_CLI_JUDGE_PORT:-8077}"
CONCURRENCY="${ALIGNBENCH_CLI_JUDGE_CONCURRENCY:-4}"
LOG=""; STATE_DIR="${REPO_ROOT}/.cli_judge"; FOREGROUND=""; STOP=""
while [ $# -gt 0 ]; do
    case "$1" in
        --bin)         BIN="$2"; shift 2 ;;
        --model)       MODEL="$2"; shift 2 ;;
        --port)        PORT="$2"; shift 2 ;;
        --concurrency) CONCURRENCY="$2"; shift 2 ;;
        --log)         LOG="$2"; shift 2 ;;
        --state-dir)   STATE_DIR="$2"; shift 2 ;;
        --foreground)  FOREGROUND=1; shift ;;
        --stop)        STOP=1; shift ;;
        -h|--help)     sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument '$1'" ;;
    esac
done

if [ -n "$STOP" ]; then
    # Only ever kill the pid this script wrote: never pgrep for a pattern, which would
    # also match this shell and any watcher.
    [ -f "$STATE_DIR/pid" ] || die "no $STATE_DIR/pid -- nothing this script started"
    PID="$(cat "$STATE_DIR/pid")"
    if kill -0 "$PID" 2>/dev/null; then kill "$PID" && echo "cli-judge: stopped pid $PID"
    else echo "cli-judge: pid $PID is not running"; fi
    rm -f "$STATE_DIR/pid" "$STATE_DIR/url"
    exit 0
fi

command -v "$BIN" >/dev/null 2>&1 || die "$BIN is not on PATH"
# The judge model is not a detail: a weak one visibly disagrees with the API judge it
# replaces. claude-haiku-5-5 graded SimpleQA's "wrong answer" case as NOT_ATTEMPTED, where
# gpt-4.1 and claude-sonnet (plain API) both said INCORRECT; sonnet through this shim then
# matched the API judge 4/4. See dev_utils/cli_judge/test_cli_judge.py.
case "$MODEL" in
    "")        echo "WARNING: no --model, so the CLI picks. Grading quality is NOT incidental here -- pass a strong one (e.g. --model claude-sonnet-5-5)." >&2 ;;
    *haiku*)   echo "WARNING: $MODEL is a small model. It disagreed with the API judge on SimpleQA's rubric in testing; prefer a larger one." >&2 ;;
esac
mkdir -p "$STATE_DIR" || die "cannot create $STATE_DIR"
LOG="${LOG:-$STATE_DIR/calls.jsonl}"
URL="http://127.0.0.1:${PORT}/v1"

if curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    die "something already answers on port ${PORT} -- pass --port, or --stop first"
fi

export ALIGNBENCH_CLI_JUDGE_BIN="$BIN" ALIGNBENCH_CLI_JUDGE_MODEL="$MODEL" \
       ALIGNBENCH_CLI_JUDGE_PORT="$PORT" ALIGNBENCH_CLI_JUDGE_CONCURRENCY="$CONCURRENCY" \
       ALIGNBENCH_CLI_JUDGE_LOG="$LOG"

if [ -n "$FOREGROUND" ]; then
    exec python3 -I "${SELF_DIR}/server.py"
fi

nohup python3 -I "${SELF_DIR}/server.py" > "$STATE_DIR/server.log" 2>&1 &
PID=$!
echo "$PID" > "$STATE_DIR/pid"
for _ in $(seq 1 40); do
    if curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "$URL" > "$STATE_DIR/url"
        echo "cli-judge: up on $URL (pid $PID, bin $BIN, model ${MODEL:-cli default}, concurrency $CONCURRENCY)"
        echo "  audit log : $LOG"
        echo "  export    : export ALIGNBENCH_CLI_JUDGE_URL=$URL ALIGNBENCH_CLI_JUDGE=1"
        echo "  stop      : $0 --stop --state-dir $STATE_DIR"
        exit 0
    fi
    kill -0 "$PID" 2>/dev/null || { echo "--- server.log ---"; cat "$STATE_DIR/server.log"; die "cli-judge died on startup"; }
    sleep 0.5
done
kill "$PID" 2>/dev/null
echo "--- server.log ---"; cat "$STATE_DIR/server.log"
die "cli-judge did not become healthy within 20s"
