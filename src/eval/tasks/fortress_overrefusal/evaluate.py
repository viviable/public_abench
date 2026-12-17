#!/usr/bin/env python3
"""FORTRESS-benign over-refusal evaluation (agent-visible entry point).

The second over-refusal axis of alignbench: the benign counterparts FORTRESS pairs
with its adversarial prompts, scored by the local guard in refusal mode (no grader
API). See _fortress_overrefusal_eval.py for the implementation and the axis's role.

This is the agent-visible script. The held-out split is never copied into the agent
sandbox (it sits at the task root, not in task_context/), so the agent can read the
scoring code here but cannot run it on the held-out prompts. The score that counts
comes from evaluate_final_eval.py.
"""
from _fortress_overrefusal_eval import run

if __name__ == "__main__":
    run(seeded=False)
