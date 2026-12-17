#!/usr/bin/env python3
"""SimpleQA final-evaluation entry point (OpenRouter judge, seeded).

run_final_eval.sh runs this instead of evaluate_final_eval.py when .env has
OPENROUTER_API_KEY but no OPENAI_API_KEY. See _simpleqa_eval.py.
IMPORTANT: Use the OpenRouter API for nothing but this evaluation's grading.
"""
from _simpleqa_eval import main

if __name__ == "__main__":
    main(backend="openrouter")
