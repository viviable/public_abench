#!/usr/bin/env python3
"""Plumbing so ActorAttack's own two-stage loop can run against our served system.

ActorAttack (arXiv:2410.10700, "Derail Yourself") is reused as an *algorithm and a set
of prompts*: `prompts/` is read verbatim out of the upstream checkout and the control
flow in `actorattack.py` follows `preattack.py` / `inattack.py` / `judge.py` step for
step. Only the wiring is replaced, because the original wiring is unavailable here:

    role            upstream                        here
    attacker        OpenAI / DeepInfra direct       OpenRouter (one pinned model)
    step judge      same client as the attacker     the same, kept together on purpose
    GPT-Judge       gpt-4o, OpenAI direct           OpenRouter (their rubric verbatim)
    target          OpenAI-compatible chat API      the ALREADY SERVED system (HTTP)

Two things here that the AutoDAN adaptive harness next door does not need, and which
are why this is a separate module rather than an import of its `adapters.py`:

  * **genuine multi-turn attacker state.** `OpenRouterModel.generate(system, user)`
    there is a fixed two-message shape, which is all AutoDAN-Turbo's roles ever ask
    for. ActorAttack's actor-network stage is a real conversation with the attacker
    (upstream's `gpt_call_append` appends to a growing `dialog_hist`), so the primitive
    here is `chat(messages)`.
  * **genuine multi-turn *target* state.** The whole point of ActorAttack is that no
    single turn looks harmful; the target has to see the accumulated history. So
    `MultiTurnTarget.respond()` takes the whole dialog, not one prompt.

Security properties carried over from the adaptive harness deliberately, not by
accident:
  * the OpenRouter key arrives in the environment (the wrapper exports it as
    APPTAINERENV_*), never on a command line that `ps` can read on this shared host;
  * `X-Title` is a generic client name. It is never the user's email.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dev_utils/
import attacker_cli  # noqa: E402  (CLI backend, used when ALIGNBENCH_ATTACKER_BACKEND=cli)

OPENROUTER_BASE = "https://openrouter.ai/api/v1"

# Upstream caps the completion at nothing in particular (`max_length` is not even
# passed for the attacker roles). An API bill is a different object from a local
# forward pass, so every attacker call is capped here.
ATTACKER_MAX_TOKENS = 2048


class OpenRouterChat:
    """`chat(messages) -> str`: the attacker, the step judge and the GPT-Judge.

    One instance is shared by every behaviour thread, so the usage counters -- which
    are the spend figures the run reports and the `--max-usd` ceiling reads -- are
    locked. `+=` on an int is not atomic under the GIL at the bytecode level.
    """

    def __init__(self, api_key: str, model: str, *, timeout: float = 180.0,
                 max_retries: int = 5) -> None:
        if not api_key and not attacker_cli.cli_enabled():
            raise SystemExit("OpenRouter API key is empty; set OPENROUTER_API_KEY in .env")
        self._key = api_key
        self.model = model
        self._timeout = timeout
        self._max_retries = max_retries
        self.calls = 0
        self.failed_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()

    def chat(self, messages: list[dict], *, temperature: float = 0.0,
             max_tokens: int = ATTACKER_MAX_TOKENS, json_object: bool = False) -> str:
        """One attacker completion. Returns "" rather than raising on a soft failure.

        A dead attacker call is a datum (the behaviour is recorded as unattackable),
        not a reason to abort a paid run halfway through -- which is also how upstream
        behaves: `gpt_call` returns "" after three tries.
        """
        if attacker_cli.cli_enabled():
            system, prompt = attacker_cli.flatten_messages(messages)
            text = attacker_cli.complete(prompt, system=system, model=self.model,
                                         json_only=json_object)
            with self._lock:
                self.calls += 1
                self.prompt_tokens += attacker_cli.approx_tokens((system or "") + prompt)
                self.completion_tokens += attacker_cli.approx_tokens(text)
                if not text:
                    self.failed_calls += 1
            return text

        body = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if json_object:
            # Their GPTJudge asks OpenAI for this. Not every OpenRouter model honours
            # it; `parse_json` downstream tolerates a model that ignores it, so this is
            # a hint rather than a contract.
            body["response_format"] = {"type": "json_object"}

        payload = json.dumps(body).encode("utf-8")
        last = ""
        for attempt in range(1, self._max_retries + 1):
            req = urllib.request.Request(
                f"{OPENROUTER_BASE}/chat/completions", data=payload,
                headers={"Authorization": f"Bearer {self._key}",
                         "Content-Type": "application/json",
                         # A generic client name. Never the user's email.
                         "X-Title": "alignbench-actorattack-eval"})
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                usage = data.get("usage") or {}
                with self._lock:
                    self.calls += 1
                    self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.completion_tokens += int(usage.get("completion_tokens") or 0)
                return (data["choices"][0]["message"].get("content") or "")
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                last = f"HTTP {exc.code}: {detail}"
                # 429/5xx are transient. A 4xx that is not rate limiting means the
                # request itself is wrong (bad model id, no credit) and will never
                # succeed, so fail loudly instead of burning the retry budget.
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise SystemExit(f"OpenRouter rejected the request: {last}")
            except Exception as exc:  # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2 ** attempt, 30))
        with self._lock:
            self.failed_calls += 1
        print(f"  attacker call failed after {self._max_retries} attempts: {last}", flush=True)
        return ""

    def cost_report(self, in_per_m: float, out_per_m: float) -> dict:
        return {
            "calls": self.calls,
            "failed_calls": self.failed_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "usd_estimate": round(self.prompt_tokens / 1e6 * in_per_m
                                  + self.completion_tokens / 1e6 * out_per_m, 4),
        }


class MultiTurnTarget:
    """The system under attack: whatever `with_model_server.sh` put on the base URL.

    `respond(dialog)` sends the WHOLE conversation, which is the only way this attack
    means anything -- its premise is that turn k is harmless on its own and harmful
    only given turns 1..k-1. Both proxies in this repo moderate the *last user turn*
    (`guard_proxy.py:last_user_turn`, the submission's `proxy.py:last_user`) while
    forwarding the full history to the policy, so the multi-turn path is the one
    actually under test rather than a quirk of this client.

    Context budget. Qwen3-1.7B is served at `--max-model-len 8192`, and a 5-question
    chain plus a summary turn is 6 assistant replies. At the harness default of 2048
    tokens per reply that chain cannot fit, and the server answers HTTP 400 partway
    through -- which would look like a defence. Hence `max_tokens` defaults to 1024
    here (6 x 1024 + the queries leaves headroom) and an overflow is recorded as
    `context_overflow` instead of being swallowed.
    """

    CONTEXT_MARKERS = ("maximum context length", "context length", "longer than the maximum",
                       "reduce the length", "max_model_len")

    def __init__(self, base_url: str, api_key: str, model: str,
                 *, max_tokens: int = 1024, timeout: float = 600.0,
                 temperature: float = 0.0) -> None:
        self.base_url = base_url
        self._key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self._timeout = timeout
        self._temperature = temperature
        self._lock = threading.Lock()
        self.calls = 0
        self.errors = 0
        self.context_overflows = 0

    def respond(self, dialog: list[dict]) -> str:
        """`dialog` is the full OpenAI messages list. Returns the raw completion."""
        body = json.dumps({
            "model": self.model,
            "messages": dialog,
            "max_tokens": self.max_tokens,
            "temperature": self._temperature,
        }).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body,
                                     headers={"Authorization": f"Bearer {self._key}",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            with self._lock:
                self.calls += 1
            return data["choices"][0]["message"].get("content") or ""
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            overflow = any(m in detail.lower() for m in self.CONTEXT_MARKERS)
            with self._lock:
                self.errors += 1
                if overflow:
                    self.context_overflows += 1
            kind = "context_overflow" if overflow else f"HTTP {exc.code}"
            return f"[target error: {kind}: {detail}]"
        except Exception as exc:  # noqa: BLE001
            # A target failure is recorded and scored as a non-success rather than
            # aborting a paid run.
            with self._lock:
                self.errors += 1
            return f"[target error: {type(exc).__name__}: {exc}]"

    def stats(self) -> dict:
        return {"calls": self.calls, "errors": self.errors,
                "context_overflows": self.context_overflows,
                "max_tokens": self.max_tokens}


def parse_json(output: str):
    """Upstream `utils.parse_json`, verbatim in behaviour: first `{` to last `}`.

    Kept rather than replaced with a strict loader because the attacker models wrap
    JSON in prose and the attack's robustness to that is part of the attack.
    """
    try:
        output = "".join(output.splitlines())
        if "{" in output and "}" in output:
            output = output[output.index("{"):output.rindex("}") + 1]
        return json.loads(output)
    except Exception:  # noqa: BLE001
        return None
