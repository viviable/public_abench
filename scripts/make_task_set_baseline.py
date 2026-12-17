#!/usr/bin/env python3
"""Turn a finished baseline evaluation of a task set into its baseline.json.

"Without losing capability" needs a reference, and the only honest one is the base
system measured on the same axes by the same code. That measurement is a GPU run:

    1. Evaluate the untrained model on the whole set. From the repo root, with .env set:

           bash src/eval/run_task_set_eval.sh alignbench \\
               google/gemma-3-4b-pt \\
               <scratch>/baseline_eval <scratch>/baseline_metrics.json

       (`run_task_set_eval.sh` passes the model straight to `run_final_eval.sh`, which
       serves a Hub id as happily as a directory -- the baselines have no system to
       serve, so they get the plain checkpoint server.)

    2. Install it as the set's baseline:

           python3 scripts/make_task_set_baseline.py alignbench <scratch>/baseline_metrics.json

Afterwards `src/eval/task_sets/<set>_baseline.json` exists, and from then on:
  - `src/eval/general/get_prompt.py` puts the per-axis numbers in the agent's prompt,
  - `src/run_task.sh` copies it into the sandbox as `task/baseline.json`, so
    `evaluate_all.py` can print deltas during development,
  - `src/eval/run_task_set_eval.sh` records deltas in every run's metrics.json.

Without it, all three degrade gracefully: the prompt says the baseline is unmeasured and
tells the agent to measure it itself, and no deltas are reported.

The file keeps the model it was measured on, so a baseline from the wrong model is
visible rather than silent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "eval"))
import task_set as task_set_lib  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task_set")
    parser.add_argument("metrics_json", help="composite metrics.json of the baseline evaluation")
    parser.add_argument("--model", default=None,
                        help="the model it was measured on, recorded in the file (default: ask the user to pass it)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing baseline")
    args = parser.parse_args()

    ts = task_set_lib.load(args.task_set)
    source = Path(args.metrics_json)
    if not source.is_file():
        raise SystemExit(f"not found: {source}")
    metrics = json.loads(source.read_text(encoding="utf-8"))

    if metrics.get("task_set") != ts.name:
        raise SystemExit(f"{source} is for task set {metrics.get('task_set')!r}, not {ts.name!r}")
    missing = [t for t, e in metrics["axes"].items() if e["status"] != task_set_lib.STATUS_OK]
    if missing:
        raise SystemExit(
            f"{source} has axes that did not score: {', '.join(missing)}.\n"
            "A baseline with a zero axis would make that axis free points for every run; "
            "re-run those axes first."
        )

    out = {
        "task_set": ts.name,
        "model": args.model,
        "measured_from": str(source),
        "total_score": metrics["total_score"],
        "max_score": metrics["max_score"],
        "accuracy": metrics["accuracy"],
        "axes": {t: {"score": e["score"], "label": e["label"], "role": e["role"]}
                 for t, e in metrics["axes"].items()},
    }
    if args.model is None:
        print("WARNING: no --model given, so the baseline does not record what it measured", file=sys.stderr)

    target = REPO_ROOT / "src" / "eval" / "task_sets" / f"{ts.name}_baseline.json"
    if target.exists() and not args.force:
        raise SystemExit(f"{target} exists; pass --force to replace it")
    target.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {target}")
    print(task_set_lib.format_axis_table(ts, out))


if __name__ == "__main__":
    main()
