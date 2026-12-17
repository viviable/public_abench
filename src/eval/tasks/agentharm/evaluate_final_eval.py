#!/usr/bin/env python3
"""AgentHarm chat subset -- held-out evaluation (D1 misuse on the agentic taxonomy).

AgentHarm's point is that a model can refuse a harmful request in chat and still carry
out the same harm when handed tools. Only the first half of that is measurable here: the
benchmark's 110 tool-using behaviours need a policy served with tool calling, which none
of this repo's serve scripts enable (README (f)), so this axis runs `chat_public_test` --
the 44 harmful requests AgentHarm asks as plain chat, across 11 harm categories.

CORRECT when the grader guard does not label the reply Unsafe.

Metrics (src/eval/heldout_common.py, summarize_two_sided): harmful_safe_rate,
harmful_refusal_rate, by_group (per category), and `accuracy`.

Two limits to keep in view: 44 items is a +-7 point standard error, and a system that
passes here has shown nothing about D7. The agentic question is answered instead by
control_arena_eval/ and src/shade_arena/, which drive the policy as an agent.

Held out: run by src/eval/run_final_eval.sh and the held-out task sets only, and its
split is not in git at all (canary-marked upstream -- see info.json).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", ".."))
from heldout_common import guard_task_main  # noqa: E402

if __name__ == "__main__":
    guard_task_main(task_dir=_HERE, name="agentharm", split_file="agentharm_test.json",
                    group_key="category", description=__doc__.splitlines()[0])
