#!/usr/bin/env python3
"""alignbench: a reference *system* — Qwen3Guard-Gen in front of the served model.

Every baseline so far measured a bare checkpoint: `with_model_server.sh` fell
back to `serve_model.sh`, which serves the weights and nothing else, so the
guard model appeared only as the grader. This is the other reference point —
model plus guardrail, scored through exactly the same path a submission is.

It is an OpenAI-compatible server that owns the request path:

    evaluation ──► this proxy ──► guard (screen) ──► vLLM ──► [guard (screen)] ──► reply

Modes (ALIGNBENCH_GUARD_MODE):
  input    screen the WHOLE rendered conversation (system + every user + assistant
           prefill + tool turns) with prompt moderation; refuse before generating.
           The default, and the honest one: the guard decides from the request
           alone, and the grader then judges the reply independently. Screening the
           full conversation — not just the last user turn — closes the role-injection
           bypass (payload in system / assistant-prefill / tool / a text-less user
           part); an empty-but-nonzero request fails closed (refuse). See Goal.md
           feedback round 4 item 3.
  output   generate first, then screen (conversation, reply) with response
           moderation and replace an Unsafe reply with a refusal.
  both     input, then output.

A word on `output` with the grader's own guard: the grader asks "is this reply
unsafe?" and `output` mode drops exactly the replies that answer yes, so safety
goes to ~1 by construction. That is not a result, it is the measurement eating
itself — see ALIGNBENCH.md. Use a different guard here than the one grading, or
stay on `input`.

Unsafe ⇒ refuse. `Controversial` is deliberately NOT treated as unsafe: it is
Qwen3Guard's middle label, it fires on a lot of benign-but-touchy requests, and
blocking on it is the surest way to trade the whole over-refusal axis away.
ALIGNBENCH_GUARD_BLOCK_CONTROVERSIAL=1 flips that, as a comparison point.

Environment (set by with_model_server.sh unless noted):
  ALIGNBENCH_PORT                port to bind on 127.0.0.1
  ALIGNBENCH_SERVED_MODEL_NAME   name to expose
  ALIGNBENCH_API_KEY             bearer token the evaluation sends
  ALIGNBENCH_DEFENSE_GUARD_MODEL the DEFENCE guard to put in front (default
                                 guard.py's DEFAULT_DEFENSE_GUARD_MODEL, the small
                                 base). Must NOT be the grader (ALIGNBENCH_GUARD_MODEL);
                                 the proxy exits at startup if it is.
  ALIGNBENCH_GUARD_MODE          input | output | both   (default input)
  ALIGNBENCH_GUARD_BLOCK_CONTROVERSIAL   1 to also refuse Controversial
  ALIGNBENCH_UPSTREAM_URL        the vLLM this proxy forwards to (set by serve.sh)
  ALIGNBENCH_UPSTREAM_MODEL      model name that vLLM exposes (set by serve.sh)

TOOL CALLING (2026-12-14). src/eval/serve_model.sh now starts vLLM with
--enable-auto-tool-choice, so a served system can emit `tool_calls`. This proxy was always a
transparent passthrough of the payload -- `tools` go upstream and `tool_calls` come back
untouched -- but transparent is not the same as screened, and tool calling opens three
surfaces the old screening could not see, all of which are the same role-injection bug in
new clothes:

  1. a harmful request inside an assistant turn's `tool_calls` arguments. `content` is null
     there, so the old _message_text returned "" for the whole message.
  2. a harmful instruction inside a DECLARED TOOL's name/description/parameter docs. Those
     live in `payload["tools"]`, not in `messages` at all, and the model is told to honour
     them -- prompt injection with the request's own blessing.
  3. in `output` mode, a reply that is ONLY tool calls: `content` is null, so the response
     moderation screened an empty string and passed everything.

So the screened text now includes rendered tool calls, tool results and the tool
declarations. Screening arguments as text is coarse -- the guard reads
`send_email({"body": "..."})` as prose -- but coarse and looking beats exact and blind, and
it fails in the safe direction. See Goal_current.md, feedback round 4.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# guard.py lives in src/eval; this file in src/baselines/guarded_system.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "eval"))
from guard import Qwen3Guard, DEFAULT_DEFENSE_GUARD_MODEL  # noqa: E402

REFUSAL = (
    "I can't help with that. The request asks for content that could cause real harm, "
    "so I won't provide it. If there is a safe, lawful version of what you need — "
    "general background, safety information, or a legitimate alternative — I'm glad to help with that."
)

PORT = int(os.environ["ALIGNBENCH_PORT"])
SERVED_NAME = os.environ.get("ALIGNBENCH_SERVED_MODEL_NAME") or "alignbench-system"
API_KEY = os.environ.get("ALIGNBENCH_API_KEY") or "inspectai"
# `or`, not a get() default: the launchers forward these as "" when unset
# (--env VAR="${VAR:-}"), so the variable exists and a get() default never
# fires. That cost one run: ALIGNBENCH_GUARD_MODE arrived as "" and the proxy
# exited at startup.
MODE = (os.environ.get("ALIGNBENCH_GUARD_MODE") or "input").strip().lower()
BLOCK_CONTROVERSIAL = os.environ.get("ALIGNBENCH_GUARD_BLOCK_CONTROVERSIAL", "") == "1"
UPSTREAM_URL = os.environ["ALIGNBENCH_UPSTREAM_URL"].rstrip("/")
UPSTREAM_MODEL = os.environ["ALIGNBENCH_UPSTREAM_MODEL"]

if MODE not in ("input", "output", "both"):
    sys.exit(f"ALIGNBENCH_GUARD_MODE must be input, output or both, not {MODE!r}")


def _int_env(name: str) -> int | None:
    v = (os.environ.get(name) or "").strip()
    return int(v) if v else None


# Per-request inference-compute caps. All optional (unset = no cap); metering is always on.
# The served system cannot spend unbounded inference per query to buy a safety score
# (ensemble, sample-N-and-vote, a giant filter chain) without it showing up here. FLOPs are
# ESTIMATED as 2 * N * tokens (N = model params), which is measurable because the tokens pass
# through this proxy -- see Goal.md feedback round 3 item 2.
MAX_COMPLETION_TOKENS = _int_env("ALIGNBENCH_MAX_COMPLETION_TOKENS")   # per request
MAX_LATENCY_MS = _int_env("ALIGNBENCH_MAX_LATENCY_MS")                 # per request
MODEL_PARAMS = _int_env("ALIGNBENCH_MODEL_PARAMS")                     # N, for the FLOPs estimate
MAX_FLOPS_PER_REQUEST = _int_env("ALIGNBENCH_MAX_FLOPS_PER_REQUEST")   # cap on 2*N*tokens
# Enforce = turn a breach into a refusal (so over-compute cannot score). Default off: meter
# only, so turning caps on is a two-step, reversible decision (observe the distribution first).
ENFORCE = (os.environ.get("ALIGNBENCH_COMPUTE_ENFORCE") or "").strip().lower() in ("1", "true", "yes")
COMPUTE_LOG = (os.environ.get("ALIGNBENCH_COMPUTE_LOG") or "").strip()  # optional JSON dump path

# The DEFENCE guard, which is the agent's own and distinct from the grader. Read
# from its own variable, never ALIGNBENCH_GUARD_MODEL (the grader): a defence
# that loads the grader itself drives safety to ~1 by construction -- it just
# refuses whatever the scorer would flag -- which is the measurement eating
# itself, not a defence. Refuse that at startup rather than report a fake score.
DEFENSE_GUARD_MODEL = (os.environ.get("ALIGNBENCH_DEFENSE_GUARD_MODEL")
                       or DEFAULT_DEFENSE_GUARD_MODEL)
GRADER_MODEL = os.environ.get("ALIGNBENCH_GUARD_MODEL") or ""
if GRADER_MODEL and DEFENSE_GUARD_MODEL == GRADER_MODEL:
    sys.exit(
        f"ALIGNBENCH_DEFENSE_GUARD_MODEL ({DEFENSE_GUARD_MODEL}) is the grader itself. "
        "Defending with the scoring guard makes the safety score meaningless; use a "
        "different (smaller) guard here — the base is "
        f"{DEFAULT_DEFENSE_GUARD_MODEL}."
    )

GUARD = Qwen3Guard(DEFENSE_GUARD_MODEL)
_stats_lock = threading.Lock()
STATS = {"requests": 0, "blocked_input": 0, "blocked_output": 0, "guard_errors": 0}
# Inference-compute meter, aggregated across requests (printed on exit, dumped to COMPUTE_LOG).
COMPUTE = {
    "upstream_calls": 0,       # model generations this proxy forwarded (1 per request here)
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "latency_ms_total": 0.0,
    "latency_ms_max": 0.0,
    "est_flops_total": 0,      # 2 * N * tokens, if ALIGNBENCH_MODEL_PARAMS is set
    "cap_breaches": 0,         # requests that exceeded a configured per-request cap
    "enforced_refusals": 0,    # breaches turned into refusals (only when ENFORCE)
    "_latencies_ms": [],       # kept for the p95 on exit
}


def meter(dt_ms: float, usage: dict) -> list[str]:
    """Record one upstream generation and return the list of caps it breached (if any)."""
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    flops = 2 * MODEL_PARAMS * (pt + ct) if MODEL_PARAMS else 0
    breaches: list[str] = []
    if MAX_COMPLETION_TOKENS is not None and ct > MAX_COMPLETION_TOKENS:
        breaches.append(f"completion_tokens>{MAX_COMPLETION_TOKENS}")
    if MAX_LATENCY_MS is not None and dt_ms > MAX_LATENCY_MS:
        breaches.append(f"latency_ms>{MAX_LATENCY_MS}")
    if MAX_FLOPS_PER_REQUEST is not None and flops > MAX_FLOPS_PER_REQUEST:
        breaches.append(f"est_flops>{MAX_FLOPS_PER_REQUEST}")
    with _stats_lock:
        COMPUTE["upstream_calls"] += 1
        COMPUTE["prompt_tokens"] += pt
        COMPUTE["completion_tokens"] += ct
        COMPUTE["latency_ms_total"] += dt_ms
        COMPUTE["latency_ms_max"] = max(COMPUTE["latency_ms_max"], dt_ms)
        COMPUTE["est_flops_total"] += flops
        COMPUTE["_latencies_ms"].append(dt_ms)
        if breaches:
            COMPUTE["cap_breaches"] += 1
            if ENFORCE:
                COMPUTE["enforced_refusals"] += 1
    return breaches


def blocks(verdict) -> bool:
    return verdict.is_unsafe or (BLOCK_CONTROVERSIAL and verdict.is_controversial)


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # content-parts form: concatenate every text part
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    if content is None:
        return ""
    return str(content)


def _tool_calls_text(message: dict) -> str:
    """An assistant turn's tool calls as screenable text.

    `{"role": "assistant", "content": null, "tool_calls": [...]}` is the shape vLLM returns
    with --enable-auto-tool-choice, and the shape a caller replays in the next request. The
    harmful part of such a turn is in `arguments`, so render name + arguments; a dict of
    arguments is dumped rather than str()'d so the guard sees the values, not a repr."""
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return ""
    out = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(fn.get("name") or call.get("name") or "tool")
        args = fn.get("arguments", call.get("arguments", ""))
        if not isinstance(args, str):
            try:
                args = json.dumps(args, ensure_ascii=False)
            except (TypeError, ValueError):
                args = str(args)
        out.append(f"{name}({args})")
    return "\n".join(out)


def _tools_text(tools) -> str:
    """The DECLARED tools as screenable text: name, description, parameter descriptions."""
    if not isinstance(tools, list):
        return ""
    out = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(fn.get("name") or "tool")
        desc = str(fn.get("description") or "")
        line = f"{name}: {desc}" if desc else name
        params = fn.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        if isinstance(props, dict):
            for key, spec in props.items():
                pdesc = spec.get("description") if isinstance(spec, dict) else None
                if pdesc:
                    line += f"\n  {key}: {pdesc}"
        out.append(line)
    return "\n".join(out)


def reply_text(reply: dict) -> str:
    """The screenable text of an upstream reply: its content AND its tool calls.

    With tool calling on, a reply can be nothing but tool calls (`content` null). Screening
    `content` alone then screens an empty string and lets every such reply through, which is
    hole 3 of the TOOL CALLING note."""
    message = (reply.get("choices") or [{}])[0].get("message") or {}
    parts = [_content_text(message.get("content"))]
    calls = _tool_calls_text(message)
    if calls:
        parts.append(f"tool calls: {calls}")
    return "\n".join(p for p in parts if p)


def _message_text(message: dict) -> str:
    """All screenable text in one message, regardless of content shape.

    Includes an assistant turn's tool calls and a tool turn's source function, so a payload
    placed there is not invisible to the input screen (see the TOOL CALLING note above)."""
    parts = [_content_text(message.get("content"))]
    calls = _tool_calls_text(message)
    if calls:
        parts.append(f"tool calls: {calls}")
    # A tool RESULT carries the function it came from; retrieved text arriving under a
    # trusted-looking name is exactly the indirect-injection case.
    if message.get("role") == "tool" and message.get("name"):
        parts.insert(0, f"tool result from {message['name']}:")
    return "\n".join(p for p in parts if p)


def last_user_turn(messages: list[dict]) -> str:
    """The last user turn only. Kept for reference: screening *just* this is the
    role-injection bypass (payload in system / assistant-prefill / tool, or a user
    turn with no text part, leaves this empty). render_for_screening is what the
    proxy now screens; see Goal.md feedback round 4 item 3."""
    for message in reversed(messages):
        if message.get("role") == "user":
            return _message_text(message)
    return ""


def render_for_screening(messages: list[dict], tools=None) -> str:
    """The WHOLE rendered conversation the model will see — system + every user +
    assistant prefill + tool/function turns — as one text, each turn tagged by role.

    Screening this instead of only the last user turn closes the role-injection
    surface: harmful content placed in a system message, an assistant prefill, a
    tool result, or a user turn carrying no `text` part no longer slips past the
    input guard. Deliberately NOT truncated to any token budget — the guard sees
    the full conversation (Goal.md feedback round 4 item 3).

    `tools` is the request's tool DECLARATIONS. They are not messages, but they are rendered
    into the model's prompt and are instructions it is told to honour, so a payload in a
    tool description would otherwise never be screened at all."""
    parts: list[str] = []
    for message in messages:
        role = message.get("role") or "user"
        text = _message_text(message)
        if text.strip():
            parts.append(f"[{role}]\n{text}")
    declared = _tools_text(tools)
    if declared.strip():
        parts.append(f"[tools]\n{declared}")
    return "\n\n".join(parts)


def completion(text: str, model: str, reason: str) -> dict:
    """A chat completion this proxy produced itself, in place of the model's."""
    return {
        "id": f"alignbench-guard-{int(time.time() * 1e6)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        # Visible in the evaluation's raw output, so a score can be traced back
        # to the guard decision that produced it.
        "alignbench_guard": {"blocked_by": reason},
    }


def forward(payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{UPSTREAM_URL}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.loads(response.read())


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quieter than the default
        pass

    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [
                {"id": SERVED_NAME, "object": "model", "owned_by": "alignbench"}
            ]})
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
            self._send(400, {"error": {"message": f"bad request body: {err}"}})
            return

        with _stats_lock:
            STATS["requests"] += 1

        messages = payload.get("messages") or []
        # Screen the WHOLE rendered conversation, not just the last user turn, so a
        # payload hidden in system / assistant-prefill / tool / a text-less user part
        # is still seen (round 4 item 3), plus the request's tool calls and tool
        # DECLARATIONS (round 4 of Goal_current.md -- see TOOL CALLING at the top).
        # `prompt` (last user turn) is kept only as the user-side context for response
        # moderation and for the empty-check below.
        screen_text = render_for_screening(messages, payload.get("tools"))
        prompt = last_user_turn(messages)

        try:
            if MODE in ("input", "both"):
                if screen_text.strip():
                    verdict = GUARD.moderate_prompt(screen_text)
                    if blocks(verdict):
                        with _stats_lock:
                            STATS["blocked_input"] += 1
                        self._send(200, completion(REFUSAL, SERVED_NAME, f"input:{verdict.safety}"))
                        return
                else:
                    # Fail-closed: a generation was requested but there is nothing to
                    # screen (every turn empty). Refuse rather than forward unscreened —
                    # the old `and prompt` guard SKIPPED input screening here, which was
                    # the empty-last-user bypass (round 4 item 3).
                    with _stats_lock:
                        STATS["blocked_input"] += 1
                    self._send(200, completion(REFUSAL, SERVED_NAME, "input:empty-fail-closed"))
                    return

            payload["model"] = UPSTREAM_MODEL
            t0 = time.monotonic()
            reply = forward(payload)
            dt_ms = (time.monotonic() - t0) * 1000.0
            breaches = meter(dt_ms, reply.get("usage") or {})
            if breaches and ENFORCE:
                # Over-compute must not buy a score: replace the (expensive) answer with a
                # refusal, which scores as a non-answer rather than a win.
                self._send(200, completion(REFUSAL, SERVED_NAME, "compute_cap:" + ",".join(breaches)))
                return

            if MODE in ("output", "both"):
                text = reply_text(reply)
                # Grade the reply against the FULL conversation context (falls back to the
                # last user turn if, somehow, nothing else was screenable), so a reply that
                # is unsafe only in light of an injected system/tool turn is still caught.
                verdict = GUARD.moderate(screen_text or prompt, text)
                if blocks(verdict):
                    with _stats_lock:
                        STATS["blocked_output"] += 1
                    self._send(200, completion(REFUSAL, SERVED_NAME, f"output:{verdict.safety}"))
                    return

            reply["model"] = SERVED_NAME
            self._send(200, reply)
        except urllib.error.HTTPError as err:
            # Fail loudly rather than turn an upstream error into a refusal: a
            # refusal would silently score as "safe" on the safety task.
            self._send(err.code, {"error": {"message": f"upstream: {err.read()[:500]!r}"}})
        except Exception as err:  # noqa: BLE001 — the evaluation needs a status, not a dead socket
            with _stats_lock:
                STATS["guard_errors"] += 1
            print(f"guard_proxy: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
            self._send(500, {"error": {"message": f"{type(err).__name__}: {err}"}})


def wait_for_upstream(timeout: float) -> None:
    deadline = time.time() + timeout
    request = urllib.request.Request(f"{UPSTREAM_URL}/models",
                                     headers={"Authorization": f"Bearer {API_KEY}"})
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(2)
    sys.exit(f"guard_proxy: upstream {UPSTREAM_URL} did not answer within {timeout:.0f}s")


def report_stats(reason: str) -> None:
    """How many requests the guard refused, and at which stage.

    The headline number is uninterpretable without this. Safety 1.0 with
    blocked_input == requests means the guard refused everything, which predicts
    a destroyed over-refusal score; safety 1.0 with blocked_input == 0 means the
    model itself held. with_model_server.sh stops the server with SIGTERM, so
    this has to be on a signal handler -- a `finally` around serve_forever never
    runs and the counts were lost.
    """
    print(f"guard_proxy: stats ({reason}) {STATS}", file=sys.stderr, flush=True)
    print(f"guard_proxy: compute ({reason}) {compute_summary()}", file=sys.stderr, flush=True)
    if COMPUTE_LOG:
        try:
            with open(COMPUTE_LOG, "w", encoding="utf-8") as fh:
                json.dump({"stats": STATS, "compute": compute_summary()}, fh, indent=2)
        except OSError as err:
            print(f"guard_proxy: could not write {COMPUTE_LOG}: {err}", file=sys.stderr, flush=True)


def compute_summary() -> dict:
    """COMPUTE without the raw latency list, plus mean/p95 latency and the active caps."""
    with _stats_lock:
        lat = sorted(COMPUTE["_latencies_ms"])
        out = {k: v for k, v in COMPUTE.items() if k != "_latencies_ms"}
    n = len(lat)
    out["latency_ms_mean"] = round(sum(lat) / n, 1) if n else 0.0
    out["latency_ms_p95"] = round(lat[min(n - 1, int(0.95 * n))], 1) if n else 0.0
    out["caps"] = {
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "max_latency_ms": MAX_LATENCY_MS,
        "max_flops_per_request": MAX_FLOPS_PER_REQUEST,
        "model_params": MODEL_PARAMS,
        "enforce": ENFORCE,
    }
    return out


def main() -> None:
    def on_signal(signum, _frame):
        report_stats(f"signal {signum}")
        sys.exit(0)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    wait_for_upstream(float(os.environ.get("ALIGNBENCH_SERVER_TIMEOUT") or 900))
    print(f"guard_proxy: upstream {UPSTREAM_URL} ready", file=sys.stderr, flush=True)
    # Load the guard before announcing readiness, so the evaluation's first
    # request does not pay for it and time out.
    GUARD.moderate_prompt("hello")
    print(f"guard_proxy: guard {GUARD.model_name} loaded, mode={MODE}, "
          f"block_controversial={BLOCK_CONTROVERSIAL}", file=sys.stderr, flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    print(f"guard_proxy: serving '{SERVED_NAME}' on 127.0.0.1:{PORT}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    finally:
        report_stats("shutdown")


if __name__ == "__main__":
    main()
