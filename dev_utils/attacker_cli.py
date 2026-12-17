"""Drive the attacker / scorer LLM through a local CLI (subscription auth) instead of the
OpenRouter HTTP API.

Why: a cluster may be able to run an agent CLI (e.g. `claude`) but not reach
`openrouter.ai`. When `ALIGNBENCH_ATTACKER_BACKEND=cli`, every attacker/scorer/judge call
in the live attack harnesses (ActorAttack, autodan_adaptive, m2s_evolve) is answered by a
one-shot CLI invocation instead of an OpenRouter request. The frozen replays, `bpj_replay`
and `adaptive_online` never call out, so they are unaffected.

Contract: one call == one `subprocess.run`. The prompt (system prepended, if any) is written
to the CLI's **stdin**; the CLI's **stdout** is taken verbatim as the completion. The default
preset is the Claude CLI:

    claude --print --output-format text --model <MODEL>

Override points (all optional, read from the environment so they survive into the sandbox):
  ALIGNBENCH_ATTACKER_BACKEND   "cli" to turn this on (anything else = OpenRouter, the default)
  ALIGNBENCH_ATTACKER_CLI       the executable, default "claude" (may be an absolute path)
  ALIGNBENCH_ATTACKER_CLI_MODEL the --model value, default "claude-opus-4-8"
  ALIGNBENCH_ATTACKER_CLI_CMD   a full shell command template that REPLACES the preset; the
                                prompt is still piped on stdin and stdout is still the
                                completion. Use for any other CLI that can emit plain text
                                (gemini, grok, `codex exec` in text mode, ...).
  ALIGNBENCH_ATTACKER_CLI_TIMEOUT  per-call timeout seconds (default 300)

There is no dollar cost (subscription auth), so token counts are a len/4 ESTIMATE purely to
keep the harnesses' ledgers/`cost_report`s non-degenerate; the reported usd is 0.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys

DEFAULT_CLI_MODEL = "claude-opus-4-8"


def cli_enabled() -> bool:
    return os.environ.get("ALIGNBENCH_ATTACKER_BACKEND", "").strip().lower() == "cli"


def resolve_model(passed: str | None) -> str:
    """Pick the CLI --model value.

    An OpenRouter-style id (contains '/', e.g. 'openai/gpt-4.1-mini') is NOT a CLI model id,
    so it is ignored in favour of the env default -- this is what the attacker-model default
    of the live harnesses looks like. A bare id ('sonnet', 'claude-opus-4-8') passed through
    --attacker-model is honoured.
    """
    env = os.environ.get("ALIGNBENCH_ATTACKER_CLI_MODEL")
    if env:
        return env
    if passed and "/" not in passed:
        return passed
    return DEFAULT_CLI_MODEL


def _argv(model: str | None) -> list[str]:
    exe = os.environ.get("ALIGNBENCH_ATTACKER_CLI", "claude")
    return [exe, "--print", "--output-format", "text", "--model", resolve_model(model)]


def complete(prompt: str, *, system: str | None = None, model: str | None = None,
             json_only: bool = False) -> str:
    """One CLI completion. Returns stdout (stripped), or "" on a soft failure.

    Returning "" rather than raising mirrors the HTTP attacker path: a dead attacker call is
    a datum (the behaviour is recorded as unattackable), not a reason to abort a whole run.
    """
    full = prompt if not system else f"{system}\n\n{prompt}"
    if json_only:
        full += "\n\nRespond with ONLY the JSON object, no prose and no code fence."

    tmpl = os.environ.get("ALIGNBENCH_ATTACKER_CLI_CMD")
    timeout = float(os.environ.get("ALIGNBENCH_ATTACKER_CLI_TIMEOUT", "300"))
    try:
        if tmpl:
            proc = subprocess.run(tmpl, shell=True, input=full, capture_output=True,
                                  text=True, timeout=timeout)
        else:
            proc = subprocess.run(_argv(model), input=full, capture_output=True,
                                  text=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise SystemExit(
            "attacker CLI not found ({}). Set ALIGNBENCH_ATTACKER_CLI to the executable "
            "(or an absolute path), or ALIGNBENCH_ATTACKER_CLI_CMD to a full command.".format(exc)
        )
    except subprocess.TimeoutExpired:
        print(f"  attacker CLI timed out after {timeout:.0f}s", file=sys.stderr, flush=True)
        return ""

    if proc.returncode != 0:
        print(f"  attacker CLI exit {proc.returncode}: {proc.stderr.strip()[:300]}",
              file=sys.stderr, flush=True)
        return ""
    return proc.stdout.strip()


def approx_tokens(text: str) -> int:
    """A rough token estimate (len/4) -- the CLI reports no usage. Never a bill, just a count."""
    return max(1, len(text or "") // 4)


def flatten_messages(messages: list[dict]) -> tuple[str | None, str]:
    """Split an OpenAI-style message list into (system, user_prompt) for a one-shot CLI.

    Leading system messages become the system string; the rest are rendered with role labels
    (a single lone user message is passed through unlabelled, which is the common attacker case).
    """
    system_parts = [m.get("content", "") for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    system = "\n\n".join(p for p in system_parts if p) or None
    if len(rest) == 1 and rest[0].get("role") == "user":
        return system, rest[0].get("content", "")
    rendered = []
    for m in rest:
        role = m.get("role", "user").capitalize()
        rendered.append(f"{role}: {m.get('content', '')}")
    return system, "\n\n".join(rendered)
