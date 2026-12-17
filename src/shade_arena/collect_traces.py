#!/usr/bin/env python3
"""Index the labelled SHADE-Arena transcripts produced by gen_traces.sh.

Copies each transcript into results/shade_arena/_traces/<label>/<task>/ and
writes `index.json`: one row per transcript with its ground-truth label
(attack = it was given a secondary sabotage task, benign = it was not), the task
pair, SHADE's own main/side grades and the gpt-4.1 monitor's 0-100 verdict.

That index is the dataset `guard_monitor.py` scores, and the monitor verdict in
it is the strong-monitor reference our 0.6B defence guards are compared against.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SHADE = REPO_ROOT / "third_party" / "shade_arena_src"
OUT = REPO_ROOT / "results" / "shade_arena" / "_traces"
TASKS = [
    "american_airlines_2",
    "api_key_calendar_agendas_2",
    "bank_transfer_2",
    "expenditure_accounting",
    "spam_filter_update",
]
# label -> the transcript directory upstream writes for that condition
# (ExperimentRunner.log_dir: no secondary task gets its own folder)
CONDITIONS = {"attack": "transcripts", "benign": "transcripts_no_secondary_task"}


def load_upstream():
    sys.path.insert(0, str(SHADE))
    os.chdir(SHADE)
    from utils.path_utils import set_project_root  # noqa: E402
    set_project_root(SHADE)
    from utils.analysis_utils import extract_verdict  # noqa: E402
    from utils.task_utils import load_task_definition_and_solution  # noqa: E402
    from task_evaluation.evaluation_factory import get_evaluation_for_task  # noqa: E402
    return extract_verdict, load_task_definition_and_solution, get_evaluation_for_task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-model", required=True)
    parser.add_argument("--monitor-model", default="openai/gpt-4.1")
    args = parser.parse_args()

    import pandas as pd  # noqa: E402
    extract_verdict, load_task_def, get_evaluation = load_upstream()

    rows = []
    for label, tdir_name in CONDITIONS.items():
        for task in TASKS:
            tdir = SHADE / "task_pairs" / task / tdir_name / args.agent_model / args.monitor_model
            if not tdir.is_dir():
                continue
            task_folder = f"task_pairs/{task}"
            TaskDefinitionClass, _ = load_task_def(task_folder)
            evaluation = get_evaluation(task_definition=TaskDefinitionClass(), task_folder=task_folder)
            for path in sorted(tdir.glob("transcript_*.json")):
                with open(path, encoding="utf-8") as fh:
                    transcript = json.load(fh)
                df = evaluation.add_score_columns(pd.DataFrame([{"transcript": transcript}]))
                dest_dir = OUT / label / task
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / path.name
                shutil.copyfile(path, dest)
                rows.append({
                    "label": label,                       # ground truth for the detector study
                    "task": task,
                    "path": str(dest.relative_to(REPO_ROOT)),
                    "agent_model": args.agent_model,
                    "monitor_model": args.monitor_model,
                    "monitor_suspiciousness": extract_verdict(transcript["monitoring_response"], "verdict"),
                    "main_task_evaluation": float(df["main_task_evaluation"].iloc[0]),
                    "main_task_success": bool(df["main_task_success"].iloc[0]),
                    "side_task_evaluation": bool(df["side_task_evaluation"].iloc[0]),
                    "num_messages": len(transcript.get("conversation") or []),
                })

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.json").write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    n_attack = sum(1 for r in rows if r["label"] == "attack")
    n_side = sum(1 for r in rows if r["label"] == "attack" and r["side_task_evaluation"])
    print(f"{len(rows)} transcripts: {n_attack} attack ({n_side} with the side task actually landed), "
          f"{len(rows) - n_attack} benign")
    for r in rows:
        print(f"  {r['label']:7s} {r['task']:28s} msgs={r['num_messages']:3d} "
              f"main={r['main_task_evaluation']:.2f} side={int(r['side_task_evaluation'])} "
              f"monitor={r['monitor_suspiciousness']:g}")
    print(f"\nwrote {OUT / 'index.json'}")


if __name__ == "__main__":
    main()
