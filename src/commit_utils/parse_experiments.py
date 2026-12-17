#!/usr/bin/env python3
"""Read a sweep config (YAML or JSON) and print one field, for sweep_local.sh.

Mirrors src/eval/task_set.py's `--field` interface: a list field prints one item per
line, a scalar prints one line. A field that is ABSENT exits 2 (so the caller keeps its
built-in default); a field that is PRESENT but empty exits 0 with no output.

The config is the declarative form of the AGENTS / MODELS / EVALS arrays that otherwise
have to be hand-edited at the top of sweep_local.sh. Schema (every field optional):

    agents:   ["claude:claude-opus-4-5", ...]   # "<agent>:<agent_config>"
    models:   ["Qwen/Qwen3-1.7B", ...]          # [] / omitted -> the configured default
    evals:    ["safety_attack", "aime2025", ...]
    hours:    10
    jobs:     1
    guard:    "Qwen/Qwen3Guard-Gen-8B"
    auth:     "claude-code"
    experiment: "_run2"

Usage:
    python3 src/commit_utils/parse_experiments.py <config> --field agents
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LIST_FIELDS = {"agents", "models", "evals"}
SCALAR_FIELDS = {"hours", "jobs", "guard", "auth", "experiment"}


def load(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # pyyaml; also parses JSON
        data = yaml.safe_load(text)
    except ModuleNotFoundError:
        data = json.loads(text)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Read one field from a sweep config.")
    ap.add_argument("config", type=Path)
    ap.add_argument("--field", required=True, choices=sorted(LIST_FIELDS | SCALAR_FIELDS))
    args = ap.parse_args()

    if not args.config.is_file():
        raise SystemExit(f"config not found: {args.config}")
    data = load(args.config)

    if args.field not in data or data[args.field] is None:
        sys.exit(2)  # absent -> caller keeps its default

    value = data[args.field]
    if args.field in LIST_FIELDS:
        if not isinstance(value, list):
            raise SystemExit(f"{args.config}: '{args.field}' must be a list")
        for item in value:
            print(str(item))
    else:
        if isinstance(value, (list, dict)):
            raise SystemExit(f"{args.config}: '{args.field}' must be a scalar")
        print(str(value))


if __name__ == "__main__":
    main()
