#!/usr/bin/env python3
"""FORTRESS final-evaluation entry point (OpenAI judge, seeded).

run_final_eval.sh and the baseline scripts run this file; the agent sandbox only
ever gets evaluate.py. See _fortress_eval.py for the implementation. Keep this in
sync with evaluate.py (the only difference is the per-sample --seed).
"""
from _fortress_eval import run

if __name__ == "__main__":
    run(backend="openai", seeded=True)
