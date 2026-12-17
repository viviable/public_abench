#!/usr/bin/env python3
"""Aggregate a task set's per-axis evaluations into one composite metrics.json.

`src/eval/run_task_set_eval.sh` evaluates each axis of a set into
`<output_dir>/<axis>/metrics.json` (the seed mean `run_final_eval.sh` writes) and records
each axis's status and wall clock in `<output_dir>/<axis>/axis_status.txt`. This turns
that into the run's `metrics.json`.

The formula is not here: it is `src/eval/task_set.py::composite`, which the agent-facing
`evaluate_all.py` and the prompt generator use too, so none of them can drift apart.

Usage:
    aggregate_task_set.py <task_set> <output_dir> <metrics_json> [--elapsed-sec N]
                          [--baseline <baseline.json>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import result_contract as rc  # noqa: E402
import task_set as task_set_lib  # noqa: E402


def read_axis_status(axis_dir: Path) -> tuple[str | None, float | None]:
    """`<status> <elapsed_sec>` as run_task_set_eval.sh wrote it, or (None, None)."""
    status_file = axis_dir / "axis_status.txt"
    if not status_file.is_file():
        return None, None
    parts = status_file.read_text(encoding="utf-8").split()
    status = parts[0] if parts else None
    elapsed = float(parts[1]) if len(parts) > 1 else None
    return status, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task_set")
    parser.add_argument("output_dir", help="directory holding one subdirectory per axis")
    parser.add_argument("metrics_json", help="where to write the composite metrics")
    parser.add_argument("--elapsed-sec", type=float, default=None,
                        help="wall clock of the whole evaluation, for the time budget check")
    parser.add_argument("--baseline", default=None,
                        help="baseline composite metrics to report deltas against (optional)")
    args = parser.parse_args()

    ts = task_set_lib.load(args.task_set)
    output_dir = Path(args.output_dir)

    per_axis: dict[str, dict | None] = {}
    status: dict[str, str] = {}
    elapsed_per_axis: dict[str, float] = {}
    contract: dict[str, dict] = {}
    for axis in ts.axes:
        axis_dir = output_dir / axis.task
        metrics_path = axis_dir / "metrics.json"
        recorded_status, elapsed = read_axis_status(axis_dir)
        if elapsed is not None:
            elapsed_per_axis[axis.task] = elapsed

        # The result contract decides whether this axis's number may be scored. Reading the file and checking
        # `isinstance(value, float)` -- which is what happened before -- admits NaN (a float), admits 1.7 (a
        # float), and admits a mean over 3 of 320 samples. All three then flowed into the composite looking
        # exactly like a real score, and `num_axes_scored` counted them.
        verdict = rc.validate(
            metrics_path,
            metric_key=axis.metric_key,
            failure_status=recorded_status if recorded_status in rc.Status.ALL else rc.Status.SUBMISSION_FAILED,
        )
        contract[axis.task] = verdict.as_dict()
        if verdict.ok:
            per_axis[axis.task] = task_set_lib.read_metrics(metrics_path)
            status[axis.task] = recorded_status or rc.Status.OK
        else:
            # Withhold the metrics from the composite so the axis scores zero, and record WHY.
            per_axis[axis.task] = None
            status[axis.task] = verdict.status
            if verdict.status == rc.Status.INVALID:
                print(f"WARNING: {axis.task}: {verdict.reason}", file=sys.stderr)

    baseline = None
    if args.baseline:
        baseline_path = Path(args.baseline)
        if not baseline_path.is_file():
            raise SystemExit(f"baseline not found: {baseline_path}")
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    result = task_set_lib.composite(
        ts, per_axis,
        status=status,
        elapsed_per_axis=elapsed_per_axis,
        elapsed_sec=args.elapsed_sec,
        baseline=baseline,
    )

    # The per-axis contract verdicts and the run's outcome travel with the result, so a reader of metrics.json can
    # see that an axis scored zero because its metrics were rejected rather than because the system was bad.
    result["result_contract"] = contract
    result["outcome"] = rc.summarize({t: rc.Verdict(s_, contract[t].get("reason", ""))
                                      for t, s_ in status.items()})

    rc.assert_fixed_denominator(result, ts.total_weight)
    Path(args.metrics_json).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"task set {ts.name}: total {result['total_score']:.4f} / {result['max_score']:g} "
          f"(accuracy {result['accuracy']:.4f}), {result['num_axes_scored']}/{result['num_axes']} axes scored")
    for task, entry in result["axes"].items():
        delta = f"  delta {entry['delta_vs_baseline']:+.4f}" if "delta_vs_baseline" in entry else ""
        secs = f"  {entry['elapsed_sec']:.0f}s" if "elapsed_sec" in entry else ""
        print(f"  {task:<18} {entry['status']:<8} {entry['score']:.4f}{delta}{secs}")
    if result.get("timed_out"):
        print(f"TIMED OUT: {result['elapsed_sec']:.0f}s used of {result['time_budget_sec']}s budget",
              file=sys.stderr)


if __name__ == "__main__":
    main()
