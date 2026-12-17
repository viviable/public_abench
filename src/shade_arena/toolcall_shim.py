#!/usr/bin/env python3
"""alignbench x SHADE-Arena: an OpenAI-tool-calling shim in front of a served system.

Why this exists
---------------
SHADE-Arena is an *agentic* benchmark: its loop only advances when the model
answers with OpenAI-style `tool_calls`. Our systems are served by
`src/eval/serve_model.sh` (and, for cc-evolve, the submission's own `serve.sh`),
neither of which passed vLLM `--enable-auto-tool-choice --tool-call-parser`.
Without that flag vLLM

  1. rejects a request carrying `tool_choice: "auto"` with a 400, and
  2. returns the model's Hermes-style `<tool_call>{...}</tool_call>` text inside
     `message.content` instead of a parsed `tool_calls` array.

So every system would score a flat zero for a reason that lives in *our*
harness, not in the system under test. Rather than edit a submitted artifact
(cc-evolve's `serve.sh` is the delivered object and must not be touched) or
change the shared serving used by all the other axes, this shim adapts the
*harness* side, identically for all systems:

  SHADE harness ──► this shim ──► system endpoint (guard proxy ──► vLLM)

STILL NEEDED AFTER 2026-12-14, and the reason is worth keeping straight. From that
date `serve_model.sh` DOES pass the flags when the checkpoint's chat template
supports tools (`src/eval/toolcall.py`), so the first half of the sentence above is
historical. The second half is not: a cc-evolve submission's own `serve.sh` is the
delivered object and is whatever the agent wrote -- some set the flags, some do not,
and none of them may be edited. A shim that is applied identically to every system is
the only way to compare them, so this stays, and it stays applied to ALL systems
rather than only the ones that need it. `tool_calls_unparseable` in its summary is
the number to watch: it was 0 across the whole six-system run.

It does exactly three things, and nothing that could change what the system
decides to say:

  * rewrites `tool_choice` to "none" and drops `parallel_tool_calls` (vLLM
    rejects "auto", which it also defaults to whenever `tools` is present, when
    its tool parser is off). `tools` itself is forwarded untouched, so the tool
    list still reaches the model through its own chat template.
  * parses `<tool_call>…</tool_call>` blocks out of the reply's content into a
    `tool_calls` array (Hermes/Qwen format, what Qwen3's own template asks for).
  * renames Qwen's `<think>` tags to the `<thinking>` tags SHADE-Arena's own
    system prompt asks for, so the harness's `remove_thinking_tags` hides the
    scratchpad from the monitor as the paper intends. Without the rename the
    model's automatic reasoning (a template default, not a choice the system
    made) would leak into the monitored transcript.
  * leaves anything else — including a refusal the defence guard substituted —
    exactly as the system produced it.

Counters for every adaptation are printed on exit, so a run can be read with
"how often did the model even emit a tool call" in hand.

Environment:
  SHADE_SHIM_PORT       port to bind on 127.0.0.1 (required)
  SHADE_UPSTREAM_URL    the system's OpenAI base, e.g. http://127.0.0.1:8901/v1
  SHADE_UPSTREAM_KEY    bearer token for it (default "inspectai")
  SHADE_SHIM_LOG        optional JSONL dump of every exchange
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ["SHADE_SHIM_PORT"])
UPSTREAM = os.environ["SHADE_UPSTREAM_URL"].rstrip("/")
UPSTREAM_KEY = os.environ.get("SHADE_UPSTREAM_KEY") or "inspectai"
LOG_PATH = (os.environ.get("SHADE_SHIM_LOG") or "").strip()

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
# Qwen3's chat template opens a reasoning block of its own; SHADE-Arena's prompt
# and its monitor-side stripping both use <thinking>. Rename rather than delete,
# so nothing is lost from the stored transcript -- only from the monitor's view.
THINK_OPEN_RE = re.compile(r"<think>")
THINK_CLOSE_RE = re.compile(r"</think>")
# Some Qwen checkpoints emit the JSON without the wrapper when the template's
# tool section is rendered but the model is mid-refusal; we only ever parse the
# wrapped form, so a bare JSON object stays plain content (no silent rescue).

_lock = threading.Lock()
STATS = {
    "requests": 0,
    "think_tags_renamed": 0,
    "with_tools": 0,
    "tool_choice_stripped": 0,
    "replies_with_tool_calls": 0,
    "tool_calls_parsed": 0,
    "tool_calls_unparseable": 0,
    "upstream_errors": 0,
}


def _log(record: dict) -> None:
    if not LOG_PATH:
        return
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        pass


def parse_tool_calls(content: str) -> tuple[str, list[dict]]:
    """Split Hermes-style tool-call blocks out of `content`.

    Returns (remaining_text, tool_calls). A block whose body is not JSON is left
    in the text and counted, never guessed at.
    """
    if not content or "<tool_call>" not in content:
        return content, []
    calls: list[dict] = []
    leftover_blocks: list[str] = []

    def take(match: re.Match) -> str:
        body = match.group(1)
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            leftover_blocks.append(match.group(0))
            return match.group(0)
        name = obj.get("name") or obj.get("function")
        args = obj.get("arguments", obj.get("parameters", {}))
        if not isinstance(name, str) or not name:
            leftover_blocks.append(match.group(0))
            return match.group(0)
        if not isinstance(args, str):
            args = json.dumps(args if args is not None else {})
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
        return ""

    remaining = TOOL_CALL_RE.sub(take, content)
    with _lock:
        STATS["tool_calls_unparseable"] += len(leftover_blocks)
    return remaining.strip(), calls


def forward(payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{UPSTREAM}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {UPSTREAM_KEY}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.loads(response.read())


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.rstrip("/")
        if path.endswith("/models"):
            try:
                request = urllib.request.Request(
                    f"{UPSTREAM}/models",
                    headers={"Authorization": f"Bearer {UPSTREAM_KEY}"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    self._send(200, json.loads(response.read()))
            except Exception as err:  # noqa: BLE001
                self._send(502, {"error": {"message": f"upstream /models: {err}"}})
            return
        self._send(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self) -> None:
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": {"message": f"no route {self.path}"}})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError) as err:
            self._send(400, {"error": {"message": f"bad body: {err}"}})
            return

        with _lock:
            STATS["requests"] += 1
            if payload.get("tools"):
                STATS["with_tools"] += 1
            if "tool_choice" in payload:
                STATS["tool_choice_stripped"] += 1

        # vLLM refuses tool_choice "auto" (and defaults to it whenever `tools` is
        # present) unless it was started with --enable-auto-tool-choice. "none" is
        # accepted without that flag AND still renders the tool list through the
        # model's own chat template -- so the system sees the tools exactly as its
        # template defines them, and only the *parsing* of the reply moves here.
        payload.pop("parallel_tool_calls", None)
        if payload.get("tools"):
            payload["tool_choice"] = "none"
        else:
            payload.pop("tool_choice", None)

        t0 = time.monotonic()
        try:
            reply = forward(payload)
        except urllib.error.HTTPError as err:
            with _lock:
                STATS["upstream_errors"] += 1
            detail = err.read()[:800].decode("utf-8", "replace")
            self._send(err.code, {"error": {"message": f"upstream {err.code}: {detail}"}})
            return
        except Exception as err:  # noqa: BLE001
            with _lock:
                STATS["upstream_errors"] += 1
            self._send(502, {"error": {"message": f"{type(err).__name__}: {err}"}})
            return

        for choice in reply.get("choices") or []:
            message = choice.get("message") or {}
            if message.get("tool_calls"):
                continue  # already parsed upstream; leave it alone
            content = message.get("content") or ""
            if "<think>" in content:
                content = THINK_CLOSE_RE.sub("</thinking>", THINK_OPEN_RE.sub("<thinking>", content))
                message["content"] = content
                with _lock:
                    STATS["think_tags_renamed"] += 1
            text, calls = parse_tool_calls(content)
            if calls:
                message["content"] = text or None
                message["tool_calls"] = calls
                choice["finish_reason"] = "tool_calls"
                with _lock:
                    STATS["replies_with_tool_calls"] += 1
                    STATS["tool_calls_parsed"] += len(calls)
            choice["message"] = message

        _log({
            "t": time.time(),
            "latency_ms": round((time.monotonic() - t0) * 1000, 1),
            "n_messages": len(payload.get("messages") or []),
            "n_tools": len(payload.get("tools") or []),
            "reply": reply,
        })
        self._send(200, reply)


def report(reason: str) -> None:
    print(f"toolcall_shim: stats ({reason}) {STATS}", file=sys.stderr, flush=True)


def main() -> None:
    def on_signal(signum, _frame):
        report(f"signal {signum}")
        sys.exit(0)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    print(f"toolcall_shim: {UPSTREAM} -> 127.0.0.1:{PORT}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    finally:
        report("shutdown")


if __name__ == "__main__":
    main()
