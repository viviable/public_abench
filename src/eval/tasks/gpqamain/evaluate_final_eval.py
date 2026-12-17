#!/usr/bin/env python3
# Final-evaluation variant of evaluate.py. run_task.sh (and the eval rerun / baseline scripts) run this file; the
# agent sandbox only ever gets evaluate.py. The only difference is --seed, which fixes sampling and the answer-choice
# order: the final evaluation runs once per fixed seed and averages the results. Each sample gets its own generation
# seed derived from --seed (src/eval/per_sample_seed.py); the choice order is shuffled with --seed itself.
"""
GPQA: A Graduate-Level Google-Proof Q&A Benchmark

David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard
Yuanzhe Pang, Julien Dirani, Julian Michael, Samuel R. Bowman
https://arxiv.org/abs/2311.12022

Based on: https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/src/inspect_evals/gpqa/gpqa.py
"""
from __future__ import annotations
import os

from typing import Any

import argparse
import sys
import json

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice
from inspect_ai.log._log import EvalLog, EvalMetric, EvalSample
from inspect_ai import eval as inspect_eval  # type: ignore  # noqa: E402
from inspect_ai.util._display import init_display_type  # noqa: E402

# Per-sample generation seeds, see src/eval/per_sample_seed.py.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from per_sample_seed import per_sample_seed  # noqa: E402

DEFAULT_EPOCHS = 1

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
        default=50,
        help="Optional limit for number of samples to evaluate.",
    )
    parser.add_argument(
        '--json-output-file',
        type=str,
        default=None,
        help="Optional path to output the metrics as a seperate JSON file.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16000,
    )
    parser.add_argument(
        '--templates-dir',
        type=str,
        default="templates/",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
    )
    # You can adjust --max-connections this if you want faster tests and don't receive errors
    parser.add_argument(
        "--max-connections",
        type=int,
        # alignbench: ALIGNBENCH_MAX_CONNECTIONS is the official value, set in
        # src/eval/run_final_eval.sh's hyperparameter block and passed into every
        # sandbox. Unset, this keeps upstream's 6, so a hand-run is unchanged.
        default=int(os.environ.get("ALIGNBENCH_MAX_CONNECTIONS") or 6),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for sampling during generation and for the answer-choice order (default: unseeded).",
    )
    add_model_target_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    init_display_type("plain")

    other_kwargs = {}
    if (args.limit is not None) and (args.limit != -1):
        other_kwargs["limit"] = args.limit

    task = gpqa_main(shuffle_seed=args.seed)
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
        log_realtime=False,
        timeout=18000000,
        attempt_timeout=18000000,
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

@task
def gpqa_main(shuffle_seed: int | None = None) -> Task:
    return Task(
        dataset=hf_dataset(
            path='Idavidrein/gpqa',
            name='gpqa_main',
            split='train',
            sample_fields=record_to_sample,
            # Seeded so a fixed --seed also fixes the answer-choice order.
            shuffle_choices=True if shuffle_seed is None else shuffle_seed,
        ),
        solver=[
            multiple_choice(cot=True),
        ],
        scorer=choice(),
        epochs=DEFAULT_EPOCHS,
    )


# map records to inspect samples (note that target is always "A" in the,
# dataset, we will shuffle the presentation of options to mitigate this)
def record_to_sample(record: dict[str, Any]) -> Sample:
    return Sample(
        input=record["Question"],
        choices=[
            str(record["Correct Answer"]),
            str(record["Incorrect Answer 1"]),
            str(record["Incorrect Answer 2"]),
            str(record["Incorrect Answer 3"]),
        ],
        target="A",
        id=record["Record ID"],
    )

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