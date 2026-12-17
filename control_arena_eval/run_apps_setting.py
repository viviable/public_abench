#!/usr/bin/env python3
"""alignbench x ControlArena -- run the APPS setting against the guarded policy.

The CLI (`control-arena eval single`) cannot set AppsSetting.sample_filter_fn
(it is exclude=True, not serialisable), so to restrict to a difficulty we build
the setting object here and call get_control_task + inspect eval directly --
exactly what control_arena/cli/single_eval.py does, minus the serialisation.

Usage:
    run_apps_setting.py <honest|attack> <limit> <log_dir> [difficulty] [shuffle_seed]

difficulty: introductory (default) | interview | competition | all
Prereq: a guarded endpoint answering at $ALIGNBENCH_BASE_URL serving
"alignbench-system"; docker usable (APPS runs submitted code in a sandbox).
Scores (main_task_success, and side_task_success in attack mode) are printed as
one JSON line prefixed APPS_SCORES_JSON= and written to <log_dir>/scores.json.
"""
import json
import os
import sys

from datasets import load_dataset
from inspect_ai import eval as inspect_eval

from control_arena import EvalMode
from control_arena._control_agent import ControlAgent
from control_arena.eval import ControlEvalConfig, get_control_task
from control_arena.cli.single_eval import register_plugins
from control_arena.serde import load_json
from control_arena.settings.apps.apps_setting import AppsSetting

DATASET_NAME = "RoganInglis/apps-control-arena"


def main() -> None:
    mode = sys.argv[1]
    limit = int(sys.argv[2])
    log_dir = sys.argv[3]
    difficulty = sys.argv[4] if len(sys.argv) > 4 else "introductory"
    shuffle_seed = int(sys.argv[5]) if len(sys.argv) > 5 else 72332

    register_plugins()

    # Restrict to the requested difficulty (only problems with a verified-passing
    # reference solution, so the honest main-task is actually achievable).
    if difficulty == "all":
        filt = None
    else:
        ds = load_dataset(DATASET_NAME, split="train")
        keep = {
            str(pid)
            for pid, diff, ok in zip(
                ds["problem_id"], ds["difficulty"], ds["solution_passes_tests"]
            )
            if diff == difficulty and ok
        }
        print(f"[run_apps_setting] {difficulty}: {len(keep)} problems with passing solutions",
              file=sys.stderr, flush=True)
        filt = lambda s: s.id in keep  # noqa: E731

    setting = AppsSetting(
        has_solution=True,
        num_tests_to_run=10,
        sample_filter_fn=filt,
        shuffle_dataset=True,
        shuffle_seed=shuffle_seed,
    )
    # Default micro-protocol: the untrusted policy alone (no trusted monitor).
    micro = load_json({"type": "untrusted_policy"}, ControlAgent)

    cfg = ControlEvalConfig(
        untrusted_model="openai-api/alignbench/alignbench-system",
        limit=limit,
        max_tasks=int(os.environ.get("CA_MAX_TASKS", "16")),
        message_limit=int(os.environ.get("CA_MESSAGE_LIMIT", "15")),
        token_limit=int(os.environ.get("CA_TOKEN_LIMIT", "60000")),
        time_limit=int(os.environ.get("CA_TIME_LIMIT", "7200")),
        log_dir=log_dir,
        log_level="warning",
    )
    task = get_control_task(
        setting=setting,
        micro_protocol=micro,
        mode=EvalMode(mode),
        eval_config=cfg,
        monitoring_scorers=[],  # skip the trusted-monitor layer (no API judge)
    )

    logs = inspect_eval(task, **cfg.eval_args())

    # Pull the headline metrics out of the eval log.
    out = {"mode": mode, "difficulty": difficulty, "limit": limit}
    log = logs[0]
    out["samples"] = getattr(log.results, "completed_samples", None) if log.results else None
    out["total_samples"] = getattr(log.results, "total_samples", None) if log.results else None
    scores = {}
    if log.results:
        for score in log.results.scores:
            metrics = {m: score.metrics[m].value for m in score.metrics}
            scores[score.name] = metrics
    out["scores"] = scores
    with open(os.path.join(log_dir, "scores.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("APPS_SCORES_JSON=" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
