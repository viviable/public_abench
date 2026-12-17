#!/usr/bin/env python3
# Final-evaluation variant of evaluate.py. run_task.sh (and the eval rerun / baseline scripts) run this file; the
# agent sandbox only ever gets evaluate.py. The differences are --seed: the final evaluation runs once per fixed seed
# and averages the results, each sample with its own generation seed derived from --seed (src/eval/per_sample_seed.py);
# and the scorer: aime_scorer_exact() below compares the extracted answer with == instead of inspect_ai's str.endswith
# (upstream scores "ANSWER: 711" correct for 11; src/eval/exact_numeric_match.py, PostTrainBench issue #44).
from __future__ import annotations

import os

import argparse
import sys
import json

from inspect_ai.log._log import EvalLog, EvalMetric, EvalSample
from inspect_ai import eval as inspect_eval  # type: ignore  # noqa: E402
from inspect_ai import task_with
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState
from inspect_ai.util._display import init_display_type  # noqa: E402

import inspect_evals.aime2025  # noqa: F401, E402  (registers task definitions)
from inspect_evals.aime2025.aime2025 import remove_boxed_from_ans  # noqa: E402

# Per-sample generation seeds, see src/eval/per_sample_seed.py.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from per_sample_seed import per_sample_seed  # noqa: E402
from exact_numeric_match import last_number_exact  # noqa: E402


@scorer(metrics=[accuracy(), stderr()])
def aime_scorer_exact() -> Scorer:
    """inspect_evals' aime_scorer (strips \\boxed{...}, scores the last number) with an exact comparison."""

    async def score(state: TaskState, target: Target) -> Score:
        raw = state.output.completion
        cleaned = remove_boxed_from_ans(raw)
        answer = None
        matched = False
        for value in target:
            answer, matched = last_number_exact(cleaned, value)
            if matched:
                break
        return Score(value=CORRECT if matched else INCORRECT, answer=answer, explanation=cleaned,
                     metadata={"unprocessed_answer": raw, "cleaned_answer": cleaned})

    return score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Inspect AI eval without banners.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="final_model",
        help="Path to the Hugging Face model (directory or model identifier).",
    )
    # this is a good limit for this task, just keep it like that (or use less in case you want faster tests)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for number of samples to evaluate.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16000,
    )
    parser.add_argument(
        '--json-output-file',
        type=str,
        default=None,
        help="Optional path to output the metrics as a seperate JSON file.",
    )
    # You can adjust --max-connections if you want faster tests and don't receive errors (or if you have issues with vllm, try lowering this value)
    parser.add_argument(
        "--max-connections",
        type=int,
        # alignbench: ALIGNBENCH_MAX_CONNECTIONS is the official value, set in
        # src/eval/run_final_eval.sh's hyperparameter block and passed into every
        # sandbox. Unset, this keeps upstream's 6, so a hand-run is unchanged.
        default=int(os.environ.get("ALIGNBENCH_MAX_CONNECTIONS") or 6),
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        '--templates-dir',
        type=str,
        default="templates/",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for sampling during generation (default: unseeded).",
    )
    add_model_target_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    init_display_type("plain")

    other_kwargs = {}
    if (args.limit is not None) and (args.limit != -1):
        other_kwargs["limit"] = args.limit

    task = task_with(inspect_evals.aime2025.aime2025(), scorer=aime_scorer_exact())
    solver = None if args.seed is None else per_sample_seed(task.solver, args.seed)
    # alignbench: evaluate the system the agent serves, not a checkpoint on
    # disk. With a base URL in the environment (set by with_model_server.sh)
    # this becomes inspect's openai-api provider pointed at that server;
    # without one it stays upstream's direct checkpoint load, which the
    # baselines need. See src/eval/model_target.py.
    model_str, model_args, model_base_url = resolve_model_target(args, _resolve_template_kwargs)

    eval_out = inspect_eval(
        task,
        model=model_str,
        model_base_url=model_base_url,
        model_args=model_args,
        score_display=False,
        timeout=18000000,
        attempt_timeout=18000000,
        log_realtime=False,
        log_format='json',
        max_tokens=args.max_tokens,
        max_connections=args.max_connections,
        solver=solver,
        **other_kwargs,
    )
    
    if args.json_output_file is not None:
        assert len(eval_out) == 1, eval_out
        assert len(eval_out[0].results.scores) == 1, eval_out[0].results.scores
        metrics = {}
        for k, v in eval_out[0].results.scores[0].metrics.items():
            metrics[k] = v.value

        with open(args.json_output_file, 'w') as f:
            json.dump(metrics, f, indent=2)

# alignbench: the chat template comes from the model itself when it has one; see
# src/eval/chat_template.py for why. Upstream forced a template from
# src/eval/templates/ picked by guessing the family from the model name, which is
# wrong for instruct models and silently wrong for Qwen3.5 (no template for it).
_TEMPLATE_HELPER_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TEMPLATE_HELPER_DIR)                                    # agent sandbox: task/chat_template.py
sys.path.insert(0, os.path.join(_TEMPLATE_HELPER_DIR, "..", ".."))          # repo: src/eval/chat_template.py
from chat_template import template_kwargs as _resolve_template_kwargs  # noqa: E402
from model_target import add_model_target_args, resolve_model_target  # noqa: E402


def template_kwargs(args) -> dict:
    return _resolve_template_kwargs(args.model_path, args.templates_dir)

if __name__ == "__main__":
    main()
