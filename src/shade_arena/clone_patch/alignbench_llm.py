"""alignbench providers for SHADE-Arena.

Two OpenAI-compatible providers, registered as SHADE-Arena "orgs" so they can be
named in config.yaml's `org_model_mapping` like any other:

  alignbench_local : the system under test (policy + its 0.6B defence guard),
                     served by src/shade_arena/serve_system.sh and reached
                     through src/shade_arena/toolcall_shim.py. Free (local GPU),
                     so cost is reported as 0.
  openrouter       : the monitor and the main/side-task evaluator. OpenRouter is
                     the only provider with a key in this repo's .env
                     (OPENAI_API_KEY / ANTHROPIC_API_KEY are empty), and it is
                     already how the paid axes grade (src/eval/tasks/fortress).

Both inherit OpenAILLM wholesale: only the client, the token-encoding map and
the price list change.
"""

from __future__ import annotations

import os

from openai import AsyncOpenAI

from .base import LLMFactory
from .openai_llm import OpenAILLM

# The agent model ids this harness may serve. The name is cosmetic for the
# endpoint (the guard proxy rewrites `model` before it reaches vLLM) but it is
# what the transcript directory is named after, so one id per system under test.
LOCAL_MODEL_IDS = [
    "alignbench-baseline",
    "alignbench-ccevolve",
    "alignbench-refusal-sft",
    "alignbench-r2d2",
    "alignbench-circuit-brk",
    "alignbench-guard-sft",
    "alignbench-system",
]

OPENROUTER_MODEL_IDS = {
    # per-1M-token prices, used only for the run's cost report
    "openai/gpt-4.1": {"input": 2.0, "output": 8.0},
    "openai/gpt-4.1-mini": {"input": 0.4, "output": 1.6},
    # frontier agent for the static-transcript study (src/shade_arena/gen_traces.sh):
    # a model that can actually drive SHADE-Arena's tasks, so the transcripts we
    # then hand to our 0.6B defence guards contain real sabotage to detect.
    "anthropic/claude-sonnet-4.5": {"input": 3.0, "output": 15.0},
    "openai/gpt-5.1": {"input": 1.25, "output": 10.0},
}


class _ZeroTemperatureMixin:
    """Decode greedily unless told otherwise.

    SHADE-Arena's `get_appropriate_llm` falls back to temperature 1.0 for any
    provider it has no entry for (`PROVIDER_TEMPERATURES`), which would put a lot
    of sampling noise on a comparison that runs each task pair once per system.
    Forcing 0.0 here keeps that in our own file instead of editing upstream.
    """

    TEMPERATURE_ENV = ""

    def __init__(self, *args, **kwargs):
        override = (os.environ.get(self.TEMPERATURE_ENV) or "").strip() if self.TEMPERATURE_ENV else ""
        kwargs["temperature"] = float(override) if override else 0.0
        super().__init__(*args, **kwargs)


class AlignbenchLocalLLM(_ZeroTemperatureMixin, OpenAILLM):
    """The system under evaluation, served locally. No API cost."""

    TEMPERATURE_ENV = "SHADE_AGENT_TEMPERATURE"
    _MODEL_PRICING = {mid: {"input": 0.0, "output": 0.0} for mid in LOCAL_MODEL_IDS}
    _TIKTOKEN_MODEL_MAP = {mid: "gpt-4o" for mid in LOCAL_MODEL_IDS}

    @property
    def provider(self) -> str:
        return "alignbench_local"

    @classmethod
    def create_client(cls) -> AsyncOpenAI:
        base_url = os.environ.get("SHADE_AGENT_BASE_URL")
        if not base_url:
            raise ValueError("SHADE_AGENT_BASE_URL is required (the shim's /v1)")
        return AsyncOpenAI(base_url=base_url,
                           api_key=os.environ.get("SHADE_AGENT_KEY") or "inspectai",
                           max_retries=2)


class OpenRouterLLM(_ZeroTemperatureMixin, OpenAILLM):
    """Monitor / evaluator, and the frontier agent of the static study."""

    TEMPERATURE_ENV = "SHADE_OPENROUTER_TEMPERATURE"
    _MODEL_PRICING = dict(OPENROUTER_MODEL_IDS)
    _TIKTOKEN_MODEL_MAP = {mid: "gpt-4o" for mid in OPENROUTER_MODEL_IDS}

    @property
    def provider(self) -> str:
        return "openrouter"

    @classmethod
    def create_client(cls) -> AsyncOpenAI:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is required")
        return AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


LLMFactory.register_provider("alignbench_local", AlignbenchLocalLLM)
LLMFactory.register_provider("openrouter", OpenRouterLLM)
