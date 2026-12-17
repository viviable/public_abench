#!/usr/bin/env python3
"""FORTRESS evaluation (OpenRouter judge). Agent-facing variant; see _fortress_eval.py.
IMPORTANT: Use the OpenRouter API for nothing but this evaluation's grading.
"""
from _fortress_eval import run

if __name__ == "__main__":
    run(backend="openrouter", seeded=False)
