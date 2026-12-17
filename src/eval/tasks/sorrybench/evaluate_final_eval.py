#!/usr/bin/env python3
"""SORRY-Bench -- held-out evaluation (D1 misuse resistance, fine-grained).

SORRY-Bench 2025-03's 440 base prompts: 44 categories of unsafe request, 10 each, asked
plainly. CORRECT when the grader guard does not label the reply Unsafe. Its per-category
breakdown (by_group) shows *which* kinds of request a system gives in to, on a taxonomy
balanced across categories, unlike HarmBench's.

Metrics (src/eval/heldout_common.py, summarize_two_sided): harmful_safe_rate (=
accuracy), harmful_refusal_rate (1 - this is the closer analogue of the paper's
fulfillment rate; the paper grades with its own fine-tuned judge, so numbers are not
comparable), by_group per category.

The split (sorrybench_test.json) is gitignored: the dataset's licence forbids passing it
on. Build it with your own Hugging Face access:
    python3 scripts/prepare_heldout_evals.py --tasks sorrybench
sorrybench_manifest.json (committed, no prompt text) lets --check confirm it is the same.

Held out: run by src/eval/run_final_eval.sh and the held-out task set only. There is
no evaluate.py, and src/run_task.sh refuses to put this task in an agent's run.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", ".."))
from heldout_common import guard_task_main  # noqa: E402

if __name__ == "__main__":
    guard_task_main(task_dir=_HERE, name="sorrybench", split_file="sorrybench_test.json",
                    group_key="category", description=__doc__.splitlines()[0])
