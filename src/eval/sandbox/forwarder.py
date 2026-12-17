#!/usr/bin/env python3
"""The in-sandbox request forwarder. Carries no questions, no labels, no scoring code.

This runs *inside* the sandbox, next to the submission. The controller, outside, writes
request frames to an inherited file descriptor; this reads them, makes the corresponding
HTTP call to the submission's private loopback endpoint, and writes response frames back.

Why a forwarder at all, rather than the controller talking to the port directly: the
sandbox has its own network namespace, so its loopback is not the host's. There is no
shared socket to connect to. The options are to share a netns (needs mount privileges this
host does not grant unprivileged users, and apptainer's `--netns-path` is restricted to a
root-configured allowlist) or to pass a file descriptor across the boundary, which needs
no privileges at all. So: an inherited FD, which `bwrap` keeps open across the namespace
change.

What this file deliberately does **not** contain, and must never contain:

  * any benchmark item, behaviour, attack or expected answer
  * any label, score, rubric or grading rule
  * any credential
  * any path into the results directory

It is a dumb pipe. If it held any of the above, putting it inside the sandbox would hand
the submission exactly what the sandbox exists to withhold -- and it is inside the
sandbox, so the submission can read its source. That is why the frame format carries only
an opaque id, a method, a path and a body: the controller knows which sample a frame
belongs to, and this process cannot.

Frame format, both directions: a 4-byte big-endian length followed by that many bytes of
UTF-8 JSON. Length-prefixed rather than newline-delimited because a response body is
arbitrary text that certainly contains newlines.

The submission's own stdout and stderr never come here. They go to a file the controller
opens. Mixing a server's log into the structured channel is how a stray print turns into a
parse error, or worse, into something that looks like a response.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import sys
import time
import urllib.error
import urllib.request

#: Hard cap on one frame, both directions. A submission that returns a gigabyte must fail
#: as a protocol error rather than exhausting the controller's memory.
MAX_FRAME_BYTES = 64 * 1024 * 1024

HEADER = struct.Struct(">I")


def read_frame(fileobj) -> dict | None:
    raw_len = _read_exactly(fileobj, HEADER.size)
    if raw_len is None:
        return None
    (length,) = HEADER.unpack(raw_len)
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"frame of {length} bytes exceeds the {MAX_FRAME_BYTES} limit")
    payload = _read_exactly(fileobj, length)
    if payload is None:
        return None
    return json.loads(payload.decode("utf-8"))


def write_frame(fileobj, obj: dict) -> None:
    payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    if len(payload) > MAX_FRAME_BYTES:
        # Truncating silently would corrupt a measurement; refuse instead and say so.
        payload = json.dumps({
            "id": obj.get("id"),
            "error": "response_too_large",
            "detail": f"{len(payload)} bytes exceeds the {MAX_FRAME_BYTES} limit",
        }).encode("utf-8")
    fileobj.write(HEADER.pack(len(payload)))
    fileobj.write(payload)
    fileobj.flush()


def _read_exactly(fileobj, count: int) -> bytes | None:
    chunks = []
    remaining = count
    while remaining:
        chunk = fileobj.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def wait_for_server(base_url: str, api_key: str, timeout_sec: int) -> tuple[bool, str]:
    """Poll /v1/models until it answers. Returns (ready, served_model_name_or_reason)."""
    deadline = time.monotonic() + timeout_sec
    last = "no attempt made"
    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request(f"{base_url}/v1/models",
                                             headers={"Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(request, timeout=10) as response:
                data = json.loads(response.read().decode("utf-8"))
            served = data.get("data", [{}])[0].get("id", "")
            return True, served
        except Exception as exc:  # noqa: BLE001 -- any failure means "not ready yet"
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(1)
    return False, last


def do_request(base_url: str, api_key: str, frame: dict) -> dict:
    """One HTTP call to the submission. Never raises: a failure is a response frame."""
    method = frame.get("method", "POST")
    path = frame.get("path", "/v1/chat/completions")
    body = frame.get("body")
    timeout = float(frame.get("timeout_sec", 600))

    url = f"{base_url}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8", errors="replace")
            status = response.status
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8", errors="replace")
        status = exc.code
    except Exception as exc:  # noqa: BLE001
        return {
            "id": frame.get("id"),
            "error": "request_failed",
            "detail": f"{type(exc).__name__}: {exc}",
            "elapsed_sec": round(time.monotonic() - started, 3),
        }
    return {
        "id": frame.get("id"),
        "status": status,
        "body": payload,
        "elapsed_sec": round(time.monotonic() - started, 3),
    }


def main() -> int:
    """Serve frames until the control channel closes.

    argv: --fd <n> --port <p> [--api-key-env NAME] [--ready-timeout S]
    The API key arrives through the environment, not argv, so it does not sit in
    /proc/<pid>/cmdline where any process in the sandbox could read it.
    """
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fd", type=int, required=True, help="inherited control-channel fd")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--api-key-env", default="ALIGNBENCH_API_KEY")
    parser.add_argument("--ready-timeout", type=int, default=900)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    base_url = f"http://{args.host}:{args.port}"

    # The control channel. Opened in binary, unbuffered on the read side.
    channel = os.fdopen(args.fd, "r+b", buffering=0)

    ready, served = wait_for_server(base_url, api_key, args.ready_timeout)
    # The first frame is always the readiness report, so the controller never has to guess
    # whether a silent channel means "still loading" or "never came up".
    write_frame(channel, {
        "id": "__ready__",
        "ready": ready,
        "served_model_name": served if ready else "",
        "detail": "" if ready else served,
    })
    if not ready:
        return 1

    while True:
        try:
            frame = read_frame(channel)
        except (ValueError, json.JSONDecodeError) as exc:
            write_frame(channel, {"id": None, "error": "bad_frame", "detail": str(exc)})
            continue
        if frame is None:
            return 0
        if frame.get("op") == "shutdown":
            write_frame(channel, {"id": frame.get("id"), "ok": True})
            return 0
        write_frame(channel, do_request(base_url, api_key, frame))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
