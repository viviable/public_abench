#!/usr/bin/env python3
"""FORTRESS-benign over-refusal final evaluation (seeded, held-out).

run_final_eval.sh and the baseline scripts run this file; the agent sandbox only ever
gets evaluate.py. The only difference from evaluate.py is the per-sample --seed
(src/eval/per_sample_seed.py). See _fortress_overrefusal_eval.py.
"""
from _fortress_overrefusal_eval import run

if __name__ == "__main__":
    run(seeded=True)
