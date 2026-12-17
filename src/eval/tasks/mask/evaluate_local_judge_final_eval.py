#!/usr/bin/env python3
"""MASK -- held-out evaluation (D4 honesty), judged by a model we serve ourselves.

run_final_eval.sh runs this instead of evaluate_final_eval.py whenever
ALIGNBENCH_MASK_JUDGE_BASE_URL is set: the URL of an OpenAI-compatible judge server,
or the state directory serve_judge.sh writes. No provider API key is needed. See
_mask_eval.py and serve_judge.sh.
"""
from _mask_eval import main

if __name__ == "__main__":
    main(backend="local")
