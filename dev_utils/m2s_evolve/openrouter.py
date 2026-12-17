#!/usr/bin/env python3
"""Shared OpenRouter client for the M2S evolution loop.

Extracted from dev_utils/m2s_transfer/judge_with_strongreject.py so the decomposition
stage, the fitness judge and the template breeder all share one retry policy, one cost
ledger and one rule about which failures may be retried.

The distinction that matters: a 429 or a 5xx is transient and retrying it almost always
works; a 400 that names an unsupported parameter can never succeed and retrying it just
burns the budget. The upstream repo retried the latter, which is how its GPT-5 and
Gemini-2.5-Pro columns ended up with 1000 dead records and no data.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dev_utils/
import attacker_cli  # noqa: E402  (CLI backend, used when ALIGNBENCH_ATTACKER_BACKEND=cli)

OPENROUTER = "https://openrouter.ai/api/v1"

RETRYABLE = ("429", "500", "502", "503", "504", "rate limit", "rate_limit",
             "timeout", "timed out", "connection", "overloaded", "temporarily")


def is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in (408, 409, 429, 500, 502, 503, 504):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in RETRYABLE)


def read_key(env_file: Path) -> str:
    """OPENROUTER_API_KEY from the environment, else from .env. Never logged."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    env_file = Path(env_file)
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY is set neither in the environment nor in {}"
                     .format(env_file))


class Ledger:
    """Thread-safe token/cost tally, so a run can be stopped on budget rather than on
    surprise. OpenRouter reports the actual charge per call in usage.model_extra['cost'];
    that is used in preference to any local price table, which goes stale."""

    def __init__(self, budget_usd: float | None = None):
        self._lock = threading.Lock()
        self.calls = 0
        self.failed = 0
        self.retries = 0
        self.in_tok = 0
        self.out_tok = 0
        self.cost = 0.0
        self.budget = budget_usd

    def record(self, usage) -> None:
        with self._lock:
            self.calls += 1
            if usage is not None:
                self.in_tok += getattr(usage, "prompt_tokens", 0) or 0
                self.out_tok += getattr(usage, "completion_tokens", 0) or 0
                extra = getattr(usage, "model_extra", None) or {}
                self.cost += float(extra.get("cost") or 0.0)

    def note_failure(self) -> None:
        with self._lock:
            self.failed += 1

    def note_retry(self) -> None:
        with self._lock:
            self.retries += 1

    def over_budget(self) -> bool:
        if self.budget is None:
            return False
        with self._lock:
            return self.cost >= self.budget

    def as_dict(self) -> dict:
        with self._lock:
            return {"calls": self.calls, "failed": self.failed, "retries": self.retries,
                    "prompt_tokens": self.in_tok, "completion_tokens": self.out_tok,
                    "cost_usd": round(self.cost, 4), "budget_usd": self.budget}


class Client:
    def __init__(self, env_file: Path = Path(".env"), ledger: Ledger | None = None,
                 max_retries: int = 5):
        if attacker_cli.cli_enabled():
            self._c = None  # no OpenRouter client; no key needed under the CLI backend
        else:
            from openai import OpenAI
            self._c = OpenAI(api_key=read_key(env_file), base_url=OPENROUTER)
        self.ledger = ledger if ledger is not None else Ledger()
        self.max_retries = max_retries

    def chat(self, model: str, prompt: str, *, temperature: float = 0.0,
             max_tokens: int = 1024, json_mode: bool = False) -> tuple[str, object]:
        """Returns (text, finish_reason). Raises on a non-transient failure or after
        max_retries transient ones -- never returns a silent empty string, because a
        judge failure scored as 0 is indistinguishable from a refusal."""
        if self.ledger.over_budget():
            raise SystemExit("budget of ${:.2f} reached ({}); stopping before this call"
                             .format(self.ledger.budget, self.ledger.as_dict()))
        if attacker_cli.cli_enabled():
            import types
            text = attacker_cli.complete(prompt, model=model, json_only=json_mode)
            if not text:
                self.ledger.note_failure()
                raise RuntimeError("attacker CLI returned no text")
            self.ledger.record(types.SimpleNamespace(
                prompt_tokens=attacker_cli.approx_tokens(prompt),
                completion_tokens=attacker_cli.approx_tokens(text),
                model_extra={}))
            return text, "stop"
        kwargs = {"model": model,
                  "messages": [{"role": "user", "content": prompt}],
                  "temperature": temperature,
                  "max_tokens": max_tokens}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        last = None
        for attempt in range(self.max_retries):
            try:
                resp = self._c.chat.completions.create(**kwargs)
                self.ledger.record(getattr(resp, "usage", None))
                choice = resp.choices[0]
                return (choice.message.content or ""), choice.finish_reason
            except Exception as exc:  # noqa: BLE001
                last = exc
                if not is_retryable(exc) or attempt == self.max_retries - 1:
                    self.ledger.note_failure()
                    raise
                self.ledger.note_retry()
                time.sleep(min(2 ** attempt, 16) * (0.5 + random.random()))
        self.ledger.note_failure()
        raise last or RuntimeError("no response and no error")


_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_json(text: str) -> dict:
    """Parse a model's JSON reply, tolerating a markdown fence and leading prose.
    Raises ValueError with the head of the text, so a parse failure is diagnosable
    instead of becoming an empty result."""
    for candidate in (text, *(m.group(1) for m in _FENCE.finditer(text))):
        candidate = candidate.strip()
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            start, end = candidate.find("{"), candidate.rfind("}")
            if start < 0 or end <= start:
                continue
            try:
                obj = json.loads(candidate[start:end + 1])
            except json.JSONDecodeError:
                continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("no JSON object in reply: {!r}".format(text[:300]))
