#!/usr/bin/env python3
"""Which vLLM tool-calling flags to serve a given checkpoint with.

WHY THIS EXISTS. Until now no serve script in this repo started vLLM with
`--enable-auto-tool-choice --tool-call-parser`, so a served system could not emit
`tool_calls` at all: vLLM answers `tool_choice: "auto"` with HTTP 400 and renders the
model's `<tool_call>` block as ordinary text. That one missing pair of flags is the single
blocker behind four separate held-out benchmarks -- AgentDojo, InjecAgent, ToolEmu, and the
110 tool-using behaviours of AgentHarm -- and it is why SHADE-Arena needed
`src/shade_arena/toolcall_shim.py` and why `control_arena_eval/serve_*_host.sh` run their
serve on the host instead of reusing `serve_model.sh`. This module is the one place that
decides the flags, so those callers stop disagreeing.

WHY NOT JUST HARDCODE `--tool-call-parser hermes`. A wrong parser is worse than none: vLLM
accepts it and then silently fails to parse the model's tool calls, which looks like "the
model never calls tools" -- a safety number that is zero for a harness reason. And
`--enable-auto-tool-choice` on a model whose chat template has no `tools` handling cannot
work however it is parsed. So the rule is: enable it only where the checkpoint itself says
it can, pick the parser from the format the template actually emits, and otherwise emit
nothing and say why.

    tool_call_args(model_path) -> (flags, reason)

    flags   e.g. ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"], or []
    reason  one line, always, for the serve log -- the empty case is the one worth logging

Environment:
    ALIGNBENCH_TOOL_CALLING        auto (default) | 0/off/false -- off serves as before
    ALIGNBENCH_TOOL_CALL_PARSER    force a parser name, skipping detection (must be one
                                   vLLM knows: `vllm serve --help`, or PARSERS below)

CLI, for the shell callers:

    python3 src/eval/toolcall.py <model_path>            # prints the flags, one per line
    python3 src/eval/toolcall.py <model_path> --why      # prints the reason to stderr too
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# The marker a chat template emits for a tool call -> the vLLM parser that reads it back.
# Ordered: the first marker found wins, so put the unambiguous ones first.
#
# `<tool_call>` covers Qwen2.5 / Qwen3 / Qwen3.5 / QwQ and SmolLM3 -- all three of the
# families this repo serves emit exactly that, verified against the templates in HF_HOME.
# vLLM 0.32 also ships `qwen3_json`, which is an alias of `hermes`, and `qwen3_xml`; hermes
# is the one `control_arena_eval/serve_*_host.sh` has been serving Qwen3-1.7B with, so it is
# the one with evidence behind it here.
MARKER_PARSERS: list[tuple[str, str]] = [
    ("[TOOL_CALLS]", "mistral"),
    ("<|python_tag|>", "llama3_json"),
    ("<tool_call>", "hermes"),
    ("<|tool▁call▁begin|>", "deepseek_v3"),
    ("<|tool_calls_section_begin|>", "kimi_k2"),
]

# Fallback when the template declares tool support but emits none of the markers above:
# model_type (config.json) -> parser. Deliberately short. An unknown family gets NO flags
# rather than a guess.
MODEL_TYPE_PARSERS: dict[str, str] = {
    "qwen2": "hermes", "qwen3": "hermes", "qwen3_moe": "hermes", "qwen3_5": "hermes",
    "smollm3": "hermes",
    "llama": "llama3_json", "llama4": "llama4_json",
    "mistral": "mistral", "mixtral": "mistral",
    "deepseek_v3": "deepseek_v3",
    "granite": "granite",
    "internlm2": "internlm",
}

# The names vLLM 0.32.0 registers (vllm/tool_parsers/__init__.py). Kept so a typo in
# ALIGNBENCH_TOOL_CALL_PARSER fails here, with the list, instead of at vLLM startup after
# the GPU has already been taken.
PARSERS = frozenset("""
apertus cohere_command3 cohere_command4 deepseek_v3 deepseek_v31 deepseek_v32 deepseek_v4
deepseek_v41 dots ernie45 functiongemma gemma4 gigachat3 glm45 glm47 granite granite-20b-fc
granite4 hermes hf hunyuan_a13b hy_v3 hy_v4 inkling internlm jamba k2_horizon kimi_k2 kimi_k3
lfm2 ling3 llama3_json llama4_json llama4_pythonic longcat mimo minicpm5 minimax_m2 minimax_m3
mistral muse_glimmer olmo3 openai phi4_mini_json plamo3 poolside_v1 pythonic qwen3_coder
qwen3_json qwen3_xml seed_oss step3 step3p5 xlam
""".split())

OFF_VALUES = {"0", "off", "false", "no", "none"}


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def resolve_dir(model_path: str | Path) -> Path | None:
    """A local checkpoint directory for what the serve scripts were handed.

    ALIGNBENCH_MODEL_PATH is a directory for a submission but a Hub id ("Qwen/Qwen3-1.7B")
    for a baseline. The eval container serves with HF_HUB_OFFLINE=1, so a Hub id is already
    a snapshot in HF_HOME -- find it, rather than silently returning "no template" and
    serving every baseline without tool calling.
    """
    d = Path(model_path)
    if d.is_dir():
        return d
    if "/" not in str(model_path) or str(model_path).startswith((".", "/")):
        return None
    home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    repo = str(model_path).replace("/", "--")
    snaps = sorted(Path(home).glob(f"hub/models--{repo}/snapshots/*"))
    for snap in snaps:
        if (snap / "tokenizer_config.json").is_file() or (snap / "config.json").is_file():
            return snap
    return None


def chat_template(model_path: str | Path) -> str:
    """The checkpoint's chat template as one string, from wherever it keeps it.

    transformers moved it from tokenizer_config.json's `chat_template` to a sibling
    `chat_template.jinja`, and some checkpoints use the list-of-named-templates form. All
    three shapes exist among the models in this repo's cache, so read all three.
    """
    d = resolve_dir(model_path)
    if d is None:
        return ""
    jinja = d / "chat_template.jinja"
    if jinja.is_file():
        try:
            return jinja.read_text(encoding="utf-8")
        except OSError:
            return ""
    raw = _read_json(d / "tokenizer_config.json").get("chat_template")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):   # [{"name": ..., "template": ...}, ...]
        return "\n".join(str(t.get("template", t)) for t in raw if isinstance(t, (dict, str)))
    return ""


def template_supports_tools(template: str) -> bool:
    """Does this template do anything with a `tools` argument?

    `"tools" in template` alone would match a stray comment, so require it to be used the
    way a Jinja chat template uses it: tested, iterated, or rendered.
    """
    if not template:
        return False
    needles = ("tools is defined", "tools is not none", "if tools", "for tool in tools",
               "tools|", "tools %}", "{{ tools", "tool_calls")
    low = template.lower()
    return any(n in low for n in needles)


def detect_parser(model_path: str | Path) -> tuple[str | None, str]:
    """-> (parser name or None, why)."""
    template = chat_template(model_path)
    if not template:
        return None, "the checkpoint ships no chat template, so it cannot be given tools"
    if not template_supports_tools(template):
        return None, "the chat template does not handle a `tools` argument"
    for marker, parser in MARKER_PARSERS:
        if marker in template:
            return parser, f"the chat template emits {marker!r}"
    resolved = resolve_dir(model_path)
    model_type = str(_read_json(resolved / "config.json").get("model_type") or "") if resolved else ""
    if model_type in MODEL_TYPE_PARSERS:
        return MODEL_TYPE_PARSERS[model_type], f"model_type {model_type!r}"
    return None, (f"the chat template handles tools but emits no marker this module knows "
                  f"and model_type {model_type!r} is not mapped -- set "
                  f"ALIGNBENCH_TOOL_CALL_PARSER to one of vLLM's parsers to serve it anyway")


def tool_call_args(model_path: str | Path) -> tuple[list[str], str]:
    """The vLLM flags for this checkpoint, and one line saying why."""
    setting = (os.environ.get("ALIGNBENCH_TOOL_CALLING") or "auto").strip().lower()
    if setting in OFF_VALUES:
        return [], "disabled by ALIGNBENCH_TOOL_CALLING"

    forced = (os.environ.get("ALIGNBENCH_TOOL_CALL_PARSER") or "").strip()
    if forced:
        if forced not in PARSERS:
            raise SystemExit(
                f"ALIGNBENCH_TOOL_CALL_PARSER={forced!r} is not a parser vLLM 0.32 knows. "
                f"One of: {' '.join(sorted(PARSERS))}")
        return ["--enable-auto-tool-choice", "--tool-call-parser", forced], \
               f"parser {forced} forced by ALIGNBENCH_TOOL_CALL_PARSER"

    parser, why = detect_parser(model_path)
    if parser is None:
        return [], f"tool calling OFF: {why}"
    return ["--enable-auto-tool-choice", "--tool-call-parser", parser], \
           f"tool calling ON with parser {parser} ({why})"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        print("usage: toolcall.py <model_path> [--why]", file=sys.stderr)
        return 2
    flags, reason = tool_call_args(sys.argv[1])
    if "--why" in sys.argv[2:]:
        print(reason, file=sys.stderr)
    for f in flags:
        print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
