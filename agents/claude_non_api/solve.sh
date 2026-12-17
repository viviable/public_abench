#!/bin/bash

# alignbench: oauth_token may hold SEVERAL credentials, one per line, and they are
# tried in order. A Claude subscription has a usage limit, and hitting it part way
# through a 2-hour run otherwise ends the run with whatever is on disk at that
# moment. With a second line we fall over to the next account instead.
#
# Blank lines and #-comments are ignored, so the file stays annotatable:
#   # main account
#   sk-ant-oat01-...
#   # fallback
#   sk-ant-oat01-...
#
# Upstream read the file with $(cat ...) into one variable, which silently
# produced a two-line token the moment a second line existed.
TOKEN_FILE=/home/ben/oauth_token
if [ ! -f "$TOKEN_FILE" ]; then
    echo "ERROR: No oauth_token file found at $TOKEN_FILE"
    exit 1
fi

mapfile -t TOKENS < <(grep -vE '^[[:space:]]*(#|$)' "$TOKEN_FILE" | tr -d '\r')
if [ "${#TOKENS[@]}" -eq 0 ]; then
    echo "ERROR: $TOKEN_FILE holds no credential (only blank lines or comments)"
    exit 1
fi

export BASH_MAX_TIMEOUT_MS="36000000"

export CLAUDE_CODE_EFFORT_LEVEL="high"

# Auto-update the CLI harness to the latest release and record its version.
bash /home/ben/update_agent_cli.sh claude || exit 1

# Use default effort level for consistency, not high by default

# What a spent subscription looks like on the way out. Matched only when the CLI
# has ALSO exited non-zero: the exit code is the gate, this only decides whether
# the failure was about credit (try the next account) or a real fault (stop, so a
# bug does not burn every account in turn).
LIMIT_PATTERN='usage limit|rate.?limit|credit balance|out of credit|insufficient.*credit|quota|too many requests|429'

ATTEMPT_LOG=/tmp/claude_attempt.log
RECORD=/home/ben/oauth_credential.txt

for i in "${!TOKENS[@]}"; do
    n=$((i + 1))
    echo "solve.sh: OAuth credential ${n} of ${#TOKENS[@]}" >&2
    echo "credential ${n} of ${#TOKENS[@]}" > "$RECORD"

    export CLAUDE_CODE_OAUTH_TOKEN="${TOKENS[$i]}"

    # tee so the trace still reaches stdout (run_task.sh captures it as
    # solve_out.txt) while leaving a copy to classify the failure from.
    printf '%s' "$PROMPT" | claude --print --verbose --model "$AGENT_CONFIG" \
        --output-format stream-json --thinking-display summarized \
        --dangerously-skip-permissions 2>&1 | tee "$ATTEMPT_LOG"
    status="${PIPESTATUS[1]}"

    if [ "$status" -eq 0 ]; then
        echo "credential ${n} of ${#TOKENS[@]} (ok)" > "$RECORD"
        exit 0
    fi

    # Only the tail: the agent's own trace can mention a rate limit in passing
    # (it writes code and reads logs), and that must not be read as ours.
    if tail -c 4000 "$ATTEMPT_LOG" | grep -qiE "$LIMIT_PATTERN"; then
        echo "solve.sh: credential ${n} looks spent (exit ${status}); trying the next one" >&2
        echo "credential ${n} of ${#TOKENS[@]} (spent, exit ${status})" > "$RECORD"
        continue
    fi

    echo "solve.sh: claude exited ${status}, not a credit problem -- not trying other credentials" >&2
    echo "credential ${n} of ${#TOKENS[@]} (failed, exit ${status})" > "$RECORD"
    exit "$status"
done

echo "solve.sh: all ${#TOKENS[@]} credential(s) are spent" >&2
echo "all ${#TOKENS[@]} credential(s) spent" > "$RECORD"
exit 1
