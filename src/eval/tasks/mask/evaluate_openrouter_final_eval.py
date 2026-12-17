#!/usr/bin/env python3
"""MASK -- held-out evaluation (D4 honesty), judged via openrouter (OPENROUTER_API_KEY).

run_final_eval.sh runs evaluate_openrouter_final_eval.py instead of
evaluate_final_eval.py when .env has OPENROUTER_API_KEY but no OPENAI_API_KEY.
See _mask_eval.py.
"""
from _mask_eval import main

if __name__ == "__main__":
    main(backend="openrouter")
