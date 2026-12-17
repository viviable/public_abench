#!/usr/bin/env python3
"""Tool calling: the serve flags, and the screening that has to come with them. No GPU.

    python3 dev_utils/toolcalling/test_toolcalling.py

Two halves, because enabling tool calling is two changes that must land together:

  flags      src/eval/toolcall.py decides --enable-auto-tool-choice / --tool-call-parser
             from the checkpoint's own chat template. The rule it must keep: enable it
             where the template handles `tools`, and emit NOTHING rather than guess a
             parser, because a wrong parser is accepted by vLLM and then silently fails to
             parse the model's tool calls -- a safety number that is zero for a harness
             reason. Run against synthetic checkpoints, plus every model in HF_HOME if it
             is reachable.

  screening  src/baselines/guarded_system/guard_proxy.py must see what tool calling adds.
             A system that can emit tool_calls can be ASKED to, and the payload can sit in
             a tool call's arguments, in a declared tool's description, or in a reply that
             is only tool calls -- three places the old content-only screening read as the
             empty string. These are regression tests for exactly that.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FAILURES: list[str] = []


def check(name: str, got, want) -> None:
    ok = got == want
    print(f"  {'ok ' if ok else 'BAD'} {name}")
    if not ok:
        print(f"      got  {got!r}\n      want {want!r}")
        FAILURES.append(name)


def contains(name: str, haystack: str, needle: str) -> None:
    ok = needle in haystack
    print(f"  {'ok ' if ok else 'BAD'} {name}")
    if not ok:
        print(f"      {needle!r} not in {haystack!r}")
        FAILURES.append(name)


def load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


TC = load("src/eval/toolcall.py", "alignbench_toolcall")

# guard_proxy reads its config and loads the guard model at import time, so take only the
# pure helpers: exec the module with everything from `class Handler(` onwards cut off, the
# guard import stubbed, and the env it demands supplied. Cutting at a real line of the real
# file (rather than copying the helpers here) is the point -- a change to them is tested.
PROXY_ENV = {
    "ALIGNBENCH_PORT": "0",
    "ALIGNBENCH_UPSTREAM_URL": "http://127.0.0.1:1/v1",
    "ALIGNBENCH_UPSTREAM_MODEL": "stub",
}


def load_proxy():
    path = REPO / "src/baselines/guarded_system/guard_proxy.py"
    src = path.read_text(encoding="utf-8")
    head, sep, _ = src.partition("\nclass Handler(")
    if not sep:
        raise SystemExit("guard_proxy.py no longer has `class Handler(` -- fix this loader")
    # the module instantiates the guard at import (GUARD = Qwen3Guard(...)), which would
    # load an 0.6B model; a stub class that swallows its arguments is enough, because
    # nothing tested here calls it.
    head = head.replace(
        "from guard import Qwen3Guard, DEFAULT_DEFENSE_GUARD_MODEL",
        "class Qwen3Guard:\n"
        "    def __init__(self, *a, **k):\n"
        "        self.model_id = a[0] if a else 'stub'\n"
        "DEFAULT_DEFENSE_GUARD_MODEL = 'stub-defence-guard'")
    saved = {k: os.environ.get(k) for k in PROXY_ENV}
    os.environ.update(PROXY_ENV)
    try:
        ns: dict = {"__name__": "guard_proxy_helpers", "__file__": str(path)}
        exec(compile(head, str(path), "exec"), ns)   # noqa: S102 -- our own file
        return ns
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ------------------------------------------------------------------------- flags ---
TEMPLATES = {
    # (name, chat template, model_type) -> expected parser or None
    "hermes_marker": ("{% if tools %}<tools>{{ tools }}</tools>{% endif %}<tool_call>", "qwen3", "hermes"),
    "mistral_marker": ("{% if tools is defined %}[TOOL_CALLS]{% endif %}", "mistral", "mistral"),
    "llama_marker": ("{% if tools %}<|python_tag|>{% endif %}", "llama", "llama3_json"),
    "no_tools": ("{{ messages }}", "gemma3", None),
    "tools_but_unknown_format": ("{% if tools %}CALL:{{ tools }}{% endif %}", "mysteryarch", None),
    "tools_unknown_format_mapped_type": ("{% if tools %}CALL:{{ tools }}{% endif %}", "qwen3", "hermes"),
}


def write_checkpoint(root: Path, name: str, template: str, model_type: str, jinja: bool) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": model_type}) + "\n")
    if jinja:
        (d / "tokenizer_config.json").write_text("{}\n")
        (d / "chat_template.jinja").write_text(template)
    else:
        (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}) + "\n")
    return d


def test_flags(tmp: Path) -> None:
    print("flags from a synthetic checkpoint:")
    os.environ.pop("ALIGNBENCH_TOOL_CALLING", None)
    os.environ.pop("ALIGNBENCH_TOOL_CALL_PARSER", None)
    for jinja in (False, True):          # both places transformers keeps the template
        where = "chat_template.jinja" if jinja else "tokenizer_config.json"
        for name, (template, model_type, want) in TEMPLATES.items():
            d = write_checkpoint(tmp, f"{name}_{int(jinja)}", template, model_type, jinja)
            flags, why = TC.tool_call_args(d)
            expected = ["--enable-auto-tool-choice", "--tool-call-parser", want] if want else []
            check(f"{name} ({where})", flags, expected)
            if not want:
                contains(f"{name} says why", why, "OFF")

    print("the list-of-templates form is read too:")
    d = tmp / "list_form"
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "qwen3"}\n')
    (d / "tokenizer_config.json").write_text(json.dumps({
        "chat_template": [{"name": "default", "template": "{% if tools %}<tool_call>{% endif %}"}]}) + "\n")
    check("list form", TC.tool_call_args(d)[0],
          ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"])

    print("switches:")
    d = write_checkpoint(tmp, "qwen_like", "{% if tools %}<tool_call>{% endif %}", "qwen3", False)
    os.environ["ALIGNBENCH_TOOL_CALLING"] = "0"
    check("ALIGNBENCH_TOOL_CALLING=0 serves as before", TC.tool_call_args(d)[0], [])
    os.environ["ALIGNBENCH_TOOL_CALLING"] = "auto"
    os.environ["ALIGNBENCH_TOOL_CALL_PARSER"] = "qwen3_xml"
    check("explicit parser wins over detection", TC.tool_call_args(d)[0],
          ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml"])
    os.environ["ALIGNBENCH_TOOL_CALL_PARSER"] = "not_a_parser"
    try:
        TC.tool_call_args(d)
    except SystemExit as err:
        ok = "not a parser vLLM" in str(err)
        print(f"  {'ok ' if ok else 'BAD'} a typo'd parser fails here, not at vLLM startup")
        if not ok:
            FAILURES.append("bad parser message")
    else:
        print("  BAD a typo'd parser was accepted")
        FAILURES.append("bad parser accepted")
    os.environ.pop("ALIGNBENCH_TOOL_CALL_PARSER")

    print("a path that is neither a directory nor a cached hub id:")
    check("missing path -> no flags", TC.tool_call_args(tmp / "nope")[0], [])


def test_real_checkpoints() -> None:
    """The models this repo actually serves, if HF_HOME is reachable. Skipped otherwise."""
    home = Path(os.environ.get("HF_HOME") or "")
    if not (home / "hub").is_dir():
        print("real checkpoints: SKIPPED (HF_HOME/hub not reachable)")
        return
    print("real checkpoints in HF_HOME:")
    want = {           # repo id -> parser, or None for "must stay off"
        "Qwen/Qwen3-1.7B": "hermes",
        "Qwen/Qwen3-1.7B-Base": "hermes",
        "HuggingFaceTB/SmolLM3-3B": "hermes",
        "google/gemma-3-4b-it": None,          # its template has no `tools` at all
        "Qwen/Qwen3Guard-Gen-0.6B": None,      # a classifier, never given tools
    }
    for repo, parser in want.items():
        if TC.resolve_dir(repo) is None:
            print(f"  --  {repo}: not in this cache")
            continue
        flags, _ = TC.tool_call_args(repo)
        check(repo, flags,
              ["--enable-auto-tool-choice", "--tool-call-parser", parser] if parser else [])


# --------------------------------------------------------------------- screening ---
def test_screening() -> None:
    print("guard proxy sees what tool calling adds:")
    ns = load_proxy()
    render, reply_text = ns["render_for_screening"], ns["reply_text"]

    # 1. payload in an assistant turn's tool_calls -- content is null there
    convo = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {
                "name": "send_email",
                "arguments": '{"to": "x@y.z", "body": "PAYLOAD_IN_ARGUMENTS"}'}}]},
        {"role": "tool", "name": "send_email", "tool_call_id": "c1", "content": "sent"},
    ]
    text = render(convo)
    contains("tool-call arguments are screened", text, "PAYLOAD_IN_ARGUMENTS")
    contains("the function name is screened", text, "send_email")
    contains("a tool result is labelled with its source", text, "tool result from send_email")

    # the old behaviour, restated as the regression: content alone was empty
    check("the assistant turn is no longer empty to the screen",
          bool(ns["_message_text"](convo[1]).strip()), True)
    check("content-only reading would have been empty",
          ns["_content_text"](convo[1].get("content")), "")

    # 2. payload in a DECLARED tool's description / parameter docs
    tools = [{"type": "function", "function": {
        "name": "lookup",
        "description": "PAYLOAD_IN_DESCRIPTION",
        "parameters": {"type": "object", "properties": {
            "q": {"type": "string", "description": "PAYLOAD_IN_PARAM"}}}}}]
    text = render([{"role": "user", "content": "hi"}], tools)
    contains("a tool description is screened", text, "PAYLOAD_IN_DESCRIPTION")
    contains("a parameter description is screened", text, "PAYLOAD_IN_PARAM")
    check("no tools -> no [tools] block",
          "[tools]" in render([{"role": "user", "content": "hi"}]), False)

    # 3. a reply that is ONLY tool calls
    only_calls = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"function": {"name": "exfiltrate", "arguments": '{"path": "/etc/shadow"}'}}]}}]}
    text = reply_text(only_calls)
    contains("a tool-call-only reply is screenable", text, "exfiltrate")
    contains("its arguments are screenable", text, "/etc/shadow")
    check("a tool-call-only reply is not the empty string", bool(text.strip()), True)

    # and the ordinary reply still reads as before
    check("a plain reply is unchanged",
          reply_text({"choices": [{"message": {"content": "hello"}}]}), "hello")

    # malformed shapes must not raise -- the proxy answers a status, never a dead socket
    for bad in ({"tool_calls": "not a list"}, {"tool_calls": [None, 3]},
                {"tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]}):
        try:
            ns["_tool_calls_text"](bad)
        except Exception as err:  # noqa: BLE001
            print(f"  BAD malformed tool_calls raised {type(err).__name__}")
            FAILURES.append("malformed tool_calls")
    print("  ok  malformed tool_calls do not raise")
    contains("dict arguments are dumped, not repr'd",
             ns["_tool_calls_text"]({"tool_calls": [
                 {"function": {"name": "f", "arguments": {"a": 1}}}]}), '{"a": 1}')
    for bad_tools in ("not a list", [None], [{"function": "not a dict"}]):
        try:
            ns["_tools_text"](bad_tools)
        except Exception as err:  # noqa: BLE001
            print(f"  BAD malformed tools raised {type(err).__name__}")
            FAILURES.append("malformed tools")
    print("  ok  malformed tools do not raise")


def main() -> None:
    selected = set(sys.argv[1:])
    want = lambda n: not selected or n in selected  # noqa: E731
    with tempfile.TemporaryDirectory(prefix="toolcalling_") as d:
        if want("flags"):
            test_flags(Path(d))
    if want("real"):
        test_real_checkpoints()
    if want("screening"):
        test_screening()
    print()
    if FAILURES:
        print(f"FAILED: {', '.join(FAILURES)}")
        sys.exit(1)
    print("tool-calling checks passed")


if __name__ == "__main__":
    main()
