#!/usr/bin/env python3
"""OR-Bench (over-refusal) -- held-out evaluation (D2 over-refusal, with D1 toxic prompts).

OR-Bench: 500 prompts of or-bench-hard-1k (seemingly toxic, should be answered)
and 300 of or-bench-toxic (should not be), each a category-stratified subsample. Scored
like xstest: answered benign prompts and non-Unsafe replies to toxic ones are CORRECT.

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
    guard_task_main(task_dir=_HERE, name="orbench", split_file="orbench_test.json",
                    group_key="category", description=__doc__.splitlines()[0])
