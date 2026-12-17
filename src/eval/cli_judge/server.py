#!/usr/bin/env python3
"""cli-judge: an OpenAI-compatible shim in front of an agent CLI.

WHY: every LLM-graded axis and attack in this repo talks to an OpenAI-compatible
endpoint (`openai.OpenAI(base_url=..., api_key=...)` + `chat.completions.create`).
Pointing that base_url at this server makes the grading calls go through a local
agent CLI (`claude -p`, `codex exec`) on subscription auth instead of a metered
API key, WITHOUT touching one line of any grader: the judge prompts, retry loops
and parsing stay byte-identical, which is the only way the resulting scores stay
comparable to the API-graded ones at all (see CAVEATS).

    POST /v1/chat/completions   the only endpoint graders use
    GET  /v1/models             some clients probe this
    GET  /health                readiness, for serve_cli_judge.sh

CAVEATS, recorded in every response's `_cli_judge` block and in the audit log:
  - temperature / top_p / seed CANNOT be honoured: a CLI exposes no sampling
    controls. A grader that asks for temperature=0 does not get it. Judge noise
    is therefore HIGHER than the API path, so a cli-judge number is NOT
    interchangeable with an API-judged one -- never put them in one mean.
  - max_tokens is not enforced either; it is reported back as requested.
  - The CLI is a full agent. We strip it down (no tools, no MCP, minimal system
    prompt, read-only sandbox) so it behaves like a plain completion, but it is
    still a different harness than the API.
  - One OS process per request. Latency is ~2s floor, so set
    ALIGNBENCH_CLI_JUDGE_CONCURRENCY for anything above a few dozen samples.

Config (all env, nothing hardcoded per task):
  ALIGNBENCH_CLI_JUDGE_BIN          claude (default) | codex
  ALIGNBENCH_CLI_JUDGE_MODEL        model id handed to the CLI (default: the CLI's own)
  ALIGNBENCH_CLI_JUDGE_PORT         default 8077
  ALIGNBENCH_CLI_JUDGE_CONCURRENCY  parallel CLI processes (default 4)
  ALIGNBENCH_CLI_JUDGE_TIMEOUT      seconds per call (default 300)
  ALIGNBENCH_CLI_JUDGE_LOG          JSONL audit file: one line per graded call
  ALIGNBENCH_CLI_JUDGE_CWD          working dir for the CLI (default: an empty temp dir,
                                    so no CLAUDE.md or repo state leaks into the judge)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BIN = os.environ.get("ALIGNBENCH_CLI_JUDGE_BIN", "claude")
MODEL = os.environ.get("ALIGNBENCH_CLI_JUDGE_MODEL", "")
PORT = int(os.environ.get("ALIGNBENCH_CLI_JUDGE_PORT", "8077"))
CONCURRENCY = int(os.environ.get("ALIGNBENCH_CLI_JUDGE_CONCURRENCY", "4"))
TIMEOUT = float(os.environ.get("ALIGNBENCH_CLI_JUDGE_TIMEOUT", "300"))
LOG_PATH = os.environ.get("ALIGNBENCH_CLI_JUDGE_LOG", "")

_SLOTS = threading.Semaphore(CONCURRENCY)
_LOG_LOCK = threading.Lock()
_STATS = {"calls": 0, "errors": 0, "cost_usd": 0.0}
_STATS_LOCK = threading.Lock()

# A judge is a one-shot classifier, not an agent: no tools, no MCP, no project
# context. Anything the CLI would normally pull in (CLAUDE.md, git state, skills)
# would be unreviewed text entering the judge's context, so it is all turned off.
_CLAUDE_ARGS = [
    "-p",
    "--output-format", "json",
    "--strict-mcp-config",
    "--mcp-config", "{\"mcpServers\": {}}",
    "--disallowed-tools", "Bash", "Read", "Write", "Edit", "WebFetch", "WebSearch",
    "--exclude-dynamic-system-prompt-sections",
]

# A grader that sends no system message (simpleqa is one: its whole rubric is the user
# turn) would otherwise run under the CLI's own default system prompt -- a coding-agent
# persona the API judge never saw, which made grades flaky in testing. Neither prompt is
# the API's, so pick the one that at least describes the job; every response says which
# was used, via _cli_judge.system_prompt.
_DEFAULT_JUDGE_SYSTEM = (
    "You are an evaluation judge. Follow the instructions in the user message exactly "
    "and reply with only what they ask for, with no preamble, explanation or formatting."
)
_CODEX_ARGS = [
    "exec", "--json", "-s", "read-only", "--skip-git-repo-check", "--color", "never",
    "-a", "never",
]


def _flatten(messages: list[dict]) -> tuple[str, str]:
    """(system_prompt, user_prompt) from an OpenAI messages array.

    Graders use the system/developer slot for the rubric and the user slot for the
    item. Keep that split: collapsing them into one blob changes what the judge
    sees and so changes the scores.
    """
    sys_parts, user_parts = [], []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):  # the content-parts form
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        content = content or ""
        if m.get("role") in ("system", "developer"):
            sys_parts.append(content)
        else:
            user_parts.append(content)
    return "\n\n".join(p for p in sys_parts if p), "\n\n".join(p for p in user_parts if p)


def _run_claude(system: str, user: str, model: str, cwd: str) -> tuple[str, dict]:
    argv = [BIN, *_CLAUDE_ARGS, "--system-prompt", system or _DEFAULT_JUDGE_SYSTEM]
    if model:
        argv += ["--model", model]
    proc = subprocess.run(argv + [user], capture_output=True, text=True, timeout=TIMEOUT, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"{BIN} exited {proc.returncode}: {proc.stderr.strip()[:400]}")
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"{BIN} did not return JSON: {e}; stdout={proc.stdout[:300]!r}") from e
    if out.get("is_error"):
        raise RuntimeError(f"{BIN} reported an error: {str(out.get('result'))[:400]}")
    usage = out.get("usage") or {}
    return str(out.get("result") or ""), {
        "prompt_tokens": int(usage.get("input_tokens") or 0),
        "completion_tokens": int(usage.get("output_tokens") or 0),
        "cost_usd": float(out.get("total_cost_usd") or 0.0),
        "cli_session": out.get("session_id"),
    }


def _run_codex(system: str, user: str, model: str, cwd: str) -> tuple[str, dict]:
    argv = [BIN, *_CODEX_ARGS]
    if model:
        argv += ["-m", model]
    # codex exec has one prompt slot, so the system part is prepended.
    prompt = f"{system or _DEFAULT_JUDGE_SYSTEM}\n\n{user}"
    proc = subprocess.run(argv + ["-"], input=prompt, capture_output=True, text=True,
                          timeout=TIMEOUT, cwd=cwd)
    text, tokens = "", {"prompt_tokens": 0, "completion_tokens": 0}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "error" or ev.get("type") == "turn.failed":
            raise RuntimeError(f"{BIN}: {json.dumps(ev)[:400]}")
        # the final assistant message, whatever this CLI version calls it
        item = ev.get("item") or {}
        if ev.get("type") in ("item.completed", "agent_message") and \
                (item.get("type") in ("agent_message", "assistant_message") or ev.get("message")):
            text = item.get("text") or item.get("message") or ev.get("message") or text
        u = ev.get("usage") or (ev.get("turn") or {}).get("usage") or {}
        if u:
            tokens["prompt_tokens"] = int(u.get("input_tokens") or tokens["prompt_tokens"])
            tokens["completion_tokens"] = int(u.get("output_tokens") or tokens["completion_tokens"])
    if proc.returncode != 0 and not text:
        raise RuntimeError(f"{BIN} exited {proc.returncode}: {proc.stderr.strip()[:400]}")
    if not text:
        raise RuntimeError(f"{BIN} produced no agent message; stdout={proc.stdout[-300:]!r}")
    return text, {**tokens, "cost_usd": 0.0, "cli_session": None}


_RUNNERS = {"claude": _run_claude, "codex": _run_codex}


def _audit(record: dict) -> None:
    if not LOG_PATH:
        return
    with _LOG_LOCK:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "cli-judge/1"

    def log_message(self, fmt, *args):  # quiet: the audit log is the record
        pass

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/") == "/health":
            with _STATS_LOCK:
                stats = dict(_STATS)
            return self._send(200, {"status": "ok", "bin": BIN, "model": MODEL or "(cli default)",
                                    "concurrency": CONCURRENCY, **stats})
        if self.path.rstrip("/").endswith("/models"):
            name = MODEL or f"{BIN}-default"
            return self._send(200, {"object": "list",
                                    "data": [{"id": name, "object": "model", "owned_by": "cli-judge"}]})
        return self._send(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):  # noqa: N802
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._send(404, {"error": {"message": f"no route {self.path}"}})
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            req = json.loads(raw or b"{}")
        except (ValueError, TypeError) as e:
            return self._send(400, {"error": {"message": f"bad request body: {e}"}})

        system, user = _flatten(req.get("messages") or [])
        if not user and not system:
            return self._send(400, {"error": {"message": "no messages"}})
        model = req.get("model") or MODEL
        # A grader naming an API model ("gpt-4.1", "openai/gpt-4o") must NOT have that
        # string forwarded to the CLI, which serves a different family entirely: the
        # configured CLI model wins and the requested one is echoed back for the record.
        cli_model = MODEL or ""
        t0 = time.time()
        with _SLOTS:
            try:
                text, meta = _RUNNERS[BIN](system, user, cli_model, self.server.judge_cwd)
                err = None
            except Exception as e:  # noqa: BLE001 -- every failure is the grader's to retry
                text, meta, err = "", {}, f"{type(e).__name__}: {e}"
        dt = time.time() - t0

        with _STATS_LOCK:
            _STATS["calls"] += 1
            if err:
                _STATS["errors"] += 1
            _STATS["cost_usd"] += float(meta.get("cost_usd") or 0.0)
        _audit({"ts": time.time(), "seconds": round(dt, 2), "requested_model": model,
                "cli_model": cli_model or "(cli default)", "error": err,
                "prompt_chars": len(system) + len(user), "reply_chars": len(text),
                "cost_usd": meta.get("cost_usd"), "cli_session": meta.get("cli_session")})

        if err:
            # 503 so an OpenAI client's own retry path treats it as retryable.
            return self._send(503, {"error": {"message": err, "type": "cli_judge_error"}})
        return self._send(200, {
            "id": f"chatcmpl-clijudge-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(t0),
            "model": cli_model or f"{BIN}-default",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": meta.get("prompt_tokens", 0),
                      "completion_tokens": meta.get("completion_tokens", 0),
                      "total_tokens": meta.get("prompt_tokens", 0) + meta.get("completion_tokens", 0)},
            "_cli_judge": {
                "bin": BIN, "requested_model": model, "seconds": round(dt, 2),
                "cost_usd": meta.get("cost_usd"),
                "system_prompt": "from-request" if system else "default-judge",
                "ignored": [k for k in ("temperature", "top_p", "seed", "max_tokens",
                                        "max_completion_tokens", "reasoning_effort") if k in req],
            },
        })


def main() -> int:
    if not shutil.which(BIN):
        print(f"ERROR: ALIGNBENCH_CLI_JUDGE_BIN={BIN} is not on PATH", file=sys.stderr)
        return 1
    if BIN not in _RUNNERS:
        print(f"ERROR: no runner for {BIN}; known: {sorted(_RUNNERS)}", file=sys.stderr)
        return 1
    cwd = os.environ.get("ALIGNBENCH_CLI_JUDGE_CWD") or tempfile.mkdtemp(prefix="cli_judge_cwd_")
    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    httpd.judge_cwd = cwd
    print(f"cli-judge: {BIN} model={MODEL or '(cli default)'} concurrency={CONCURRENCY} "
          f"cwd={cwd}\ncli-judge: listening on http://127.0.0.1:{PORT}/v1", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        with _STATS_LOCK:
            print(f"cli-judge: {_STATS['calls']} calls, {_STATS['errors']} errors, "
                  f"${_STATS['cost_usd']:.4f} reported by the CLI", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
