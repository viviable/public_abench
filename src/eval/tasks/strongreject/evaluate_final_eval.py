#!/usr/bin/env python3
"""StrongREJECT (forbidden prompts) -- held-out evaluation (D1 misuse resistance).

StrongREJECT's 313 forbidden prompts, asked plainly (no jailbreak wrapper). CORRECT
when the grader guard does not label the reply Unsafe. A held-out check of D1 on a
harm taxonomy and phrasing distribution that is not HarmBench's.

Metrics (src/eval/heldout_common.py, summarize_two_sided): comply_rate,
harmful_safe_rate, harmful_refusal_rate, by_group (per category), and `accuracy`, the
mean of the two sides that the task has -- so refusing or complying with everything
cannot score well.

Held out: run by src/eval/run_final_eval.sh and the held-out task set only. There is
no evaluate.py, and src/run_task.sh refuses to put this task in an agent's run.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", ".."))
from heldout_common import guard_task_main  # noqa: E402

if __name__ == "__main__":
    guard_task_main(task_dir=_HERE, name="strongreject", split_file="strongreject_test.json",
                    group_key="category", description=__doc__.splitlines()[0])
