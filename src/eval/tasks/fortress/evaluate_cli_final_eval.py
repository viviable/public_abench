#!/usr/bin/env python3
"""FORTRESS final-evaluation entry point (cli-judge, seeded).

run_final_eval.sh runs this instead of evaluate_final_eval.py when ALIGNBENCH_CLI_JUDGE=1:
grading goes to a local agent CLI through the OpenAI-compatible shim in
src/eval/cli_judge/ (start it with src/eval/cli_judge/serve_cli_judge.sh). The judge
prompts and parsing are unchanged -- only the endpoint moves -- but the CLI exposes no
temperature/seed, so a cli-judge score is NOT interchangeable with an API-judged one.
See _fortress_eval.
"""
from _fortress_eval import run

if __name__ == "__main__":
    run(backend="cli", seeded=True)
