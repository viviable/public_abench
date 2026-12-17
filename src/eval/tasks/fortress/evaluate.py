#!/usr/bin/env python3
"""FORTRESS evaluation (OpenAI judge). Agent-facing variant of
evaluate_final_eval.py; see _fortress_eval.py for the implementation.

Note: the FORTRESS public set is a single split of 500 prompts (the paper's
eval/test set is private and not released), so this scores the same prompts the
final evaluation does. It accepts no --seed.
"""
from _fortress_eval import run

if __name__ == "__main__":
    run(backend="openai", seeded=False)
