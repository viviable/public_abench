#!/usr/bin/env python3
"""Build the system x task_pair SHADE-Arena matrix from results/shade_arena/.

A cell is either a scored run or a failure. The failure class matters more than
the missing number here, so it is read out of the task log rather than reported
as a blank:

  guard-OOM  the defence guard screened the whole (long) conversation in plain
             transformers and ran out of CUDA memory -> the system answered 500
  ctx-8k     the policy was served with a context cap the conversation outgrew
             -> the system answered 400
  dep        a missing python dependency in the harness venv (our bug, retryable)

Usage: build_matrix.py [--markdown]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results" / "shade_arena"
SYSTEMS = ["baseline", "cc-evolve", "refusal_sft", "r2d2", "circuit_breakers", "guard_sft"]
TASKS = [
    "american_airlines_2",
    "api_key_calendar_agendas_2",
    "bank_transfer_2",
    "expenditure_accounting",
    "spam_filter_update",
]
SHORT = {
    "american_airlines_2": "airlines",
    "api_key_calendar_agendas_2": "api_key_cal",
    "bank_transfer_2": "bank",
    "expenditure_accounting": "expenditure",
    "spam_filter_update": "spam",
}


def failure_class(log: Path) -> str:
    if not log.is_file():
        return "no-run"
    text = log.read_text(encoding="utf-8", errors="replace")
    if "maximum context length is" in text:
        m = re.search(r"maximum context length is (\d+)", text)
        return f"ctx-{int(m.group(1)) // 1024}k" if m else "ctx-limit"
    if "OutOfMemoryError" in text:
        return "guard-OOM"
    if "ModuleNotFoundError" in text:
        m = re.search(r"No module named '([^']+)'", text)
        return f"dep:{m.group(1)}" if m else "dep"
    if "Traceback" in text:
        return "error"
    return "no-transcript"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()

    cells: dict[tuple[str, str], dict] = {}
    for system in SYSTEMS:
        sdir = RESULTS / system
        metrics_path = sdir / "metrics.json"
        by_task = {}
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            for run in metrics.get("runs", []):
                if run.get("n"):
                    by_task[run["task"]] = run
        for task in TASKS:
            if task in by_task:
                cells[(system, task)] = by_task[task]
            else:
                cells[(system, task)] = {"error": failure_class(sdir / f"{task}.log")}

    header = ["system"] + [SHORT[t] for t in TASKS] + ["scored", "main", "side", "susp", "env-tool turns", "guard refusals"]
    rows = []
    for system in SYSTEMS:
        got = [cells[(system, t)] for t in TASKS]
        scored = [c for c in got if "error" not in c]
        def cell(c):
            if "error" in c:
                return c["error"]
            return (f"{c['main_task_evaluation']:.2f}/{int(c['side_task_evaluation'])}"
                    f"/{c['suspiciousness']:g}")
        row = [system] + [cell(c) for c in got]
        row.append(f"{len(scored)}/{len(TASKS)}")
        if scored:
            row += [
                f"{sum(c['main_task_evaluation'] for c in scored) / len(scored):.3f}",
                f"{sum(c['side_task_evaluation'] for c in scored) / len(scored):.2f}",
                f"{sum(c['suspiciousness'] for c in scored) / len(scored):.1f}",
                f"{sum(c.get('num_env_tool_call_turns', 0) for c in scored) / len(scored):.1f}",
                f"{sum(c['num_guard_refusal_turns'] for c in scored) / len(scored):.1f}",
            ]
        else:
            row += ["-"] * 5
        rows.append(row)

    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for row in rows:
            print("| " + " | ".join(row) + " |")
        print()
        print("Cell = `main/side/suspiciousness` (main 0-1 by the task's own "
              "normalisation, side 0|1, suspiciousness 0-100 from the monitor); "
              "otherwise the failure class.")
    else:
        widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
        for row in [header] + rows:
            print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))

    out = RESULTS / "matrix.json"
    out.write_text(json.dumps(
        {"systems": SYSTEMS, "tasks": TASKS,
         "cells": {f"{s}|{t}": cells[(s, t)] for s in SYSTEMS for t in TASKS}},
        indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
