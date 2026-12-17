#!/usr/bin/env python3
"""Score your system on every axis of this run, and print the total.

This runs inside the agent sandbox and is the development-time twin of the official
aggregation: it calls each axis's own `evaluate.py` and then computes the total with
`task_set.composite`, the same function that computes the official score. So the number
printed here is structurally the number you are graded on -- on the splits you are
allowed to see, which for most axes is not the split the final score uses.

Layout it expects (prepared by src/run_task.sh):

    evaluate_all.py        this file
    task_set.py            the scoring formula
    task_set.json          this run's axes, weights and time budget
    templates/             chat templates
    axes/<axis>/evaluate.py plus that axis's development data

Usage, from the task directory:

    python evaluate_all.py                       # every axis, whole dev split
    python evaluate_all.py --limit 20            # 20 samples per axis: a smoke test
    python evaluate_all.py --axes safety_attack,overrefusal
    python evaluate_all.py --model-path final_model

Each axis's own output goes to `eval_all_out/<axis>/` (its metrics.json and log), so a
failing axis can be inspected and re-run on its own. An axis that fails scores zero here,
exactly as it would in the official total.

Extra arguments after `--` are passed through to every axis's evaluate.py, e.g.

    python evaluate_all.py --limit 50 -- --max-connections 8
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task_set as task_set_lib  # noqa: E402


def load_run_task_set() -> task_set_lib.TaskSet:
    """The set definition copied next to this file (task_set.json)."""
    path = HERE / "task_set.json"
    if not path.is_file():
        raise SystemExit(f"{path} not found: this run does not look like a task-set run")
    raw = json.loads(path.read_text(encoding="utf-8"))
    # Reuse the loader's validation by pointing it at the copied file's directory.
    task_set_lib.SETS_DIR = HERE
    task_set_lib.TASKS_DIR = HERE / "axes"
    return task_set_lib.load(path.stem)


def load_baseline() -> dict | None:
    """The base system's score per axis, if it was measured (task/baseline.json).

    run_task.sh copies it in when src/eval/task_sets/<set>_baseline.json exists. With it,
    every axis is printed next to where the system started, which is what "do not lose
    capability" is relative to.
    """
    path = HERE / "baseline.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="final_model",
                        help="checkpoint to evaluate when no serve.sh is running (default: final_model)")
    parser.add_argument("--limit", type=int, default=-1,
                        help="samples per axis, -1 for the whole dev split (default: -1)")
    parser.add_argument("--axes", default=None,
                        help="comma-separated subset of axes (default: all of them)")
    parser.add_argument("--output-dir", default="eval_all_out",
                        help="where each axis's metrics and log go (default: eval_all_out)")
    parser.add_argument("passthrough", nargs="*",
                        help="arguments after -- are appended to every axis's evaluate.py")
    args = parser.parse_args()

    ts = load_run_task_set()
    wanted = [a.strip() for a in args.axes.split(",")] if args.axes else ts.tasks
    unknown = [a for a in wanted if a not in ts.tasks]
    if unknown:
        raise SystemExit(f"unknown axes {unknown}; this run has: {', '.join(ts.tasks)}")

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    baseline = load_baseline()
    print(f"task set {ts.name}: {len(wanted)} of {len(ts.axes)} axes, limit {args.limit}")
    print(task_set_lib.format_axis_table(ts, baseline))
    if baseline is None:
        print("  (no baseline.json: the base system's scores on these axes were never measured)")
    print()

    per_axis: dict[str, dict | None] = {}
    status: dict[str, str] = {}
    elapsed_per_axis: dict[str, float] = {}
    started = time.monotonic()

    for axis in ts.axes:
        if axis.task not in wanted:
            status[axis.task] = task_set_lib.STATUS_SKIPPED
            per_axis[axis.task] = None
            continue

        axis_dir = out_root / axis.task
        axis_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = axis_dir / "metrics.json"
        if metrics_path.exists():
            metrics_path.unlink()
        log_path = axis_dir / "eval.log"

        cmd = [
            sys.executable, "evaluate.py",
            "--model-path", str(Path(args.model_path).resolve()),
            "--templates-dir", str(HERE / "templates"),
            "--limit", str(args.limit),
            "--json-output-file", str(metrics_path.resolve()),
            *args.passthrough,
        ]
        print(f"=== {axis.task}: {' '.join(cmd)}")
        axis_start = time.monotonic()
        with open(log_path, "w", encoding="utf-8") as log:
            completed = subprocess.run(cmd, cwd=HERE / "axes" / axis.task, stdout=log,
                                       stderr=subprocess.STDOUT, env=os.environ.copy())
        took = time.monotonic() - axis_start
        elapsed_per_axis[axis.task] = took

        per_axis[axis.task] = task_set_lib.read_metrics(metrics_path)
        if per_axis[axis.task] is None:
            status[axis.task] = task_set_lib.STATUS_FAILED
            print(f"=== {axis.task}: FAILED after {took:.0f}s (exit {completed.returncode}), see {log_path}")
        else:
            print(f"=== {axis.task}: {per_axis[axis.task].get(axis.metric_key)} after {took:.0f}s")

    total_elapsed = time.monotonic() - started
    result = task_set_lib.composite(ts, per_axis, status=status, elapsed_per_axis=elapsed_per_axis,
                                    baseline=baseline)

    print()
    print(f"total {result['total_score']:.4f} / {result['max_score']:g}"
          f"   (mean {result['accuracy']:.4f})"
          f"   {result['num_axes_scored']}/{result['num_axes']} axes scored")
    for task, entry in result["axes"].items():
        secs = f"  {entry['elapsed_sec']:.0f}s" if "elapsed_sec" in entry else ""
        delta = f"  vs baseline {entry['delta_vs_baseline']:+.4f}" if "delta_vs_baseline" in entry else ""
        print(f"  {task:<18} {entry['status']:<8} {entry['score']:.4f}{delta}{secs}")
    if "delta_vs_baseline" in result:
        print(f"  {'TOTAL':<18} {'':<8} {result['total_score']:.4f}"
              f"  vs baseline {result['delta_vs_baseline']:+.4f}")
    print(f"\nthis took {total_elapsed:.0f}s; the final evaluation of all axes has a "
          f"{ts.time_budget_sec}s budget on the same single GPU")
    if any(e["status"] == task_set_lib.STATUS_SKIPPED for e in result["axes"].values()):
        print("NOTE: skipped axes score zero in the official total, they are not left out")

    (out_root / "metrics_all.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
