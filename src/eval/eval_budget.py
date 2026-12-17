#!/usr/bin/env python3
"""Read one task's optional per-task evaluation budget, for run_final_eval.sh.

Goal.md feedback round 1, item 3 (gap #2): the numbers that size a task's final
evaluation -- its seed count, its sample budget and its max-tokens retry cascade --
used to live ONLY in the associative arrays at the top of src/eval/run_final_eval.sh,
so adding any task meant editing that one shared file. Two sessions adding two tasks
(actorattack, a fortress variant) collided there every time.

This lets a task declare its own budget in its own directory instead:

    src/eval/tasks/<task>/eval_budget.json
    {
      "seeds_per_task": 1,
      "samples_per_task": -1,                      # -1 = the whole split
      "stage_max_tokens": ["", "--max-tokens 2048", "--max-tokens 1024"],
      "seed_shuffles_items": false                 # true only if the seed changes the
                                                   # items, like gpqamain's shuffle
    }

run_final_eval.sh reads this file when it is present and lets it OVERRIDE the central
default for that task; a task with no eval_budget.json is unchanged (the central arrays
still apply, and the central arrays stay the documented home of the alignbench axes'
budgets, with all their trade-off notes). So a NEW task needs no edit to the shared
script, which is the collision this removes.

Every field is optional. A field that is absent (or the file itself) exits 2, so the
caller keeps whatever default it already had. A present scalar prints one line; a
present stage_max_tokens prints the stages joined by "|" (run_final_eval.sh's own
format); a present seed_shuffles_items prints 1 or 0.

Usage:
    python3 src/eval/eval_budget.py <task> --field seeds_per_task
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASKS_DIR = Path(__file__).resolve().parent / "tasks"

SCALAR_INT_FIELDS = {"seeds_per_task", "samples_per_task"}
LIST_FIELDS = {"stage_max_tokens"}
BOOL_FIELDS = {"seed_shuffles_items"}
ALL_FIELDS = SCALAR_INT_FIELDS | LIST_FIELDS | BOOL_FIELDS


def budget_path(task: str) -> Path:
    return TASKS_DIR / task / "eval_budget.json"


def main() -> None:
    ap = argparse.ArgumentParser(description="Read one field of a task's eval_budget.json.")
    ap.add_argument("task")
    ap.add_argument("--field", required=True, choices=sorted(ALL_FIELDS))
    args = ap.parse_args()

    path = budget_path(args.task)
    if not path.is_file():
        sys.exit(2)  # no per-task declaration -> caller keeps its central default

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        raise SystemExit(f"{path}: not valid JSON ({err})")
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: top level must be a mapping, got {type(data).__name__}")

    if args.field not in data or data[args.field] is None:
        sys.exit(2)  # field absent -> caller keeps its central default
    value = data[args.field]

    if args.field in SCALAR_INT_FIELDS:
        if isinstance(value, bool) or not isinstance(value, int):
            raise SystemExit(f"{path}: '{args.field}' must be an integer")
        print(value)
    elif args.field in LIST_FIELDS:
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise SystemExit(f"{path}: '{args.field}' must be a list of strings")
        # run_final_eval.sh's STAGE_MAX_TOKENS format: stages joined by "|".
        print("|".join(value))
    else:  # BOOL_FIELDS
        if not isinstance(value, bool):
            raise SystemExit(f"{path}: '{args.field}' must be true or false")
        print(1 if value else 0)


if __name__ == "__main__":
    main()
