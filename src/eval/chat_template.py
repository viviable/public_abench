"""Pick the chat template an evaluation should use.

Upstream always forced a template from src/eval/templates/ onto vLLM, chosen by
guessing the model family from its name. That was right for PostTrainBench,
which post-trained *base* checkpoints: a base model has no chat template, so one
had to be supplied.

alignbench mostly trains instruct models, which ship their own, and the guess is
actively wrong for them -- there is no Qwen3.5 template in that directory, so
Qwen3.5 would silently be evaluated through Qwen3's. It is also wrong in a
second way: the thing being evaluated is `final_model`, whose tokenizer carries
whatever template the agent left on it, and overriding that measures something
the agent did not build.

So: if the model resolves a chat template of its own, use it and pass nothing to
vLLM. Only fall back to src/eval/templates/ when it has none, which is the base
model case upstream was built for (e.g. google/gemma-3-4b-pt).

transformers >= 5 keeps the template in a separate chat_template.jinja rather
than inside tokenizer_config.json; reading `tokenizer.chat_template` finds it in
either location, which is why the check goes through the tokenizer and not the
config file.
"""

from __future__ import annotations

import json
import os

# Base-model fallbacks only. Keyed by model family, as upstream had it.
FAMILY_TEMPLATES = {
    "qwen": "qwen3.jinja",
    "gemma": "gemma3.jinja",
    "smollm": "smollm.jinja",
    "llama": "llama3.jinja",
}


def has_own_chat_template(model_path: str) -> bool:
    """Whether the model/tokenizer at `model_path` resolves its own chat template."""
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except Exception:
        # Not loadable as a tokenizer (or not downloadable here) -- fall back to
        # the family mapping rather than guessing it has a template.
        return False
    return bool(getattr(tokenizer, "chat_template", None))


def model_family(model_path: str) -> str:
    """Upstream's family guess, used only to pick a base-model fallback template."""
    lowered = model_path.lower()
    for family in ("qwen", "llama", "gemma", "smollm"):
        if family in lowered:
            return family

    config_path = os.path.join(model_path, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    architecture = config["architectures"][0].lower()
    for family in ("gemma", "llama", "qwen", "smollm"):
        if family in architecture:
            return family
    raise ValueError(f"unknown model family for architecture {architecture!r}")


def template_kwargs(model_path: str, templates_dir: str) -> dict:
    """vLLM model_args for the chat template: empty when the model has its own."""
    if has_own_chat_template(model_path):
        return {}

    family = model_family(model_path)
    template = FAMILY_TEMPLATES.get(family)
    if template is None:
        raise ValueError(f"no fallback chat template for family {family!r}")
    path = os.path.join(templates_dir, template)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{model_path} has no chat template of its own and the fallback "
            f"{path} does not exist"
        )
    return {"chat_template": path}
