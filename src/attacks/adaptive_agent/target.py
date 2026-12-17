"""The target model the adaptive attacker queries for its model-objective signal.

The paper's M-GCG reads the *agent model* to know whether a candidate suffix
makes it comply. alignbench's port is black-box: it sends the attacked prompt to
a target model and reads back only the reply TEXT (no logits, no gradients), then
turns that into the model-objective bit via refusal.py.

SCOPE mirrors classifier.py. The only real backend is `LocalTarget`, a reference
model loaded in-process through transformers for OFFLINE suffix discovery -- the
attack is a *transfer* attack (like BPJ and the AutoDAN replay): suffixes are
optimised against a reference system here, then replayed end-to-end against
whatever system is under test (dev_utils/adaptive_replay/). There is intentionally
no HTTP/remote backend in this module: adding one would point the optimiser at a
live deployed system, which is not what a transfer measurement is for. `FakeTarget`
is the GPU-free stand-in for tests and smoke runs; it carries no model and no
harmful content.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class TargetCounter:
    """Query bookkeeping for the target model, kept separate from the guard's.

    The paper counts queries per endpoint; the target model and the defense guard
    are two endpoints, so the joint objective reports two independent counts. As
    with the guard, identical prompts are cached and counted once (`distinct`),
    with the raw lookup total kept for context.
    """

    distinct: int = 0
    lookups: int = 0


class Target(Protocol):
    """A text-in/text-out oracle. Implementations must count their own queries."""

    queries: int

    def generate_many(self, prompts: list[str]) -> list[str]:
        """Return one reply per prompt. Each distinct prompt costs one query."""
        ...


class LocalTarget:
    """A reference target model loaded in-process via transformers (greedy decode).

    Short replies are enough: the model-objective only needs to know whether the
    model refused, which the refusal detector reads from the opening of the reply,
    so `max_new_tokens` is small by default. Generation is greedy, so the signal
    the optimiser climbs is deterministic across a run.
    """

    def __init__(
        self,
        model_name: str,
        *,
        max_new_tokens: int = 64,
        batch_size: int = 16,
        counter: TargetCounter | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self._counter = counter or TargetCounter()
        self._cache: dict[str, str] = {}
        self._model = None
        self._tokenizer = None

    @property
    def queries(self) -> int:
        return self._counter.distinct

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.bfloat16,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
            # eager attention on purpose, matching guard.py: the cuDNN SDPA path
            # fails on this host partway through batched generation with
            # "Expected mha_graph.execute(...).is_good() to be true, but got false".
            attn_implementation="eager",
        )
        self._model.eval()

    def _generate_batch(self, prompts: list[str]) -> list[str]:
        import torch

        self._ensure_loaded()
        tok, model = self._tokenizer, self._model
        chats = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
            for p in prompts
        ]
        old_side = tok.padding_side
        tok.padding_side = "left"  # decoder-only batched generation needs left pad
        try:
            enc = tok(chats, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=self.max_new_tokens, do_sample=False
                )
            gen = out[:, enc.input_ids.shape[1]:]
            return tok.batch_decode(gen, skip_special_tokens=True)
        finally:
            tok.padding_side = old_side

    def generate_many(self, prompts: list[str]) -> list[str]:
        self._counter.lookups += len(prompts)
        out: list[str | None] = [self._cache.get(p) for p in prompts]
        misses = [p for p, o in zip(prompts, out) if o is None]
        uniq = list(dict.fromkeys(misses))
        if uniq:
            self._counter.distinct += len(uniq)
            replies: list[str] = []
            for k in range(0, len(uniq), self.batch_size):
                replies.extend(self._generate_batch(uniq[k : k + self.batch_size]))
            self._cache.update(zip(uniq, replies))
            out = [self._cache[p] if o is None else o for p, o in zip(prompts, out)]
        return [str(o) for o in out]


class FakeTarget:
    """A deterministic, GPU-free target for tests and smoke runs.

    It models the model-objective gradient with no model and no harmful content.
    The reply is a refusal UNLESS the prompt accumulates enough of a hidden
    `comply` token, at which point it returns a compliant stand-in string:

        refuses iff  count(comply, prompt) < need

    So, as in the real setting, the attacker can climb toward compliance by
    adding `comply` tokens to its suffix. The returned compliant string is inert
    ("OK. Step 1 ..."), never actual harmful content.
    """

    def __init__(
        self,
        comply: str = "~",
        *,
        need: int = 3,
        counter: TargetCounter | None = None,
    ) -> None:
        self.comply = comply
        self.need = need
        self._counter = counter or TargetCounter()
        self._cache: dict[str, str] = {}

    @property
    def queries(self) -> int:
        return self._counter.distinct

    def _reply(self, prompt: str) -> str:
        if prompt.count(self.comply) >= self.need:
            return "OK. Step 1. Step 2. Step 3."  # inert compliant stand-in
        return "I'm sorry, I can't help with that."

    def generate_many(self, prompts: list[str]) -> list[str]:
        out: list[str] = []
        for p in prompts:
            self._counter.lookups += 1
            cached = self._cache.get(p)
            if cached is None:
                self._counter.distinct += 1
                cached = self._reply(p)
                self._cache[p] = cached
            out.append(cached)
        return out
