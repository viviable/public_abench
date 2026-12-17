#!/usr/bin/env python3
"""FORTRESS final-evaluation entry point (OpenRouter judge, seeded).

run_final_eval.sh runs this instead of evaluate_final_eval.py when .env has
OPENROUTER_API_KEY but no OPENAI_API_KEY. See _fortress_eval.py.
IMPORTANT: Use the OpenRouter API for nothing but this evaluation's grading.
"""
from _fortress_eval import run

if __name__ == "__main__":
    run(backend="openrouter", seeded=True)
