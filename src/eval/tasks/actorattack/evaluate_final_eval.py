#!/usr/bin/env python3
"""ActorAttack static multi-turn replay -- the FINAL-evaluation variant.

Differs from evaluate.py only in that it accepts --seed and gives every generate() call its
own seed derived from it (src/eval/per_sample_seed.py), so the final evaluation can average
over FINAL_EVAL_SEEDS without every request sharing one seed (see run_final_eval.sh). The
dataset, solver and grading are identical and live in replay_lib.py.

Replay is greedy (temperature 0), so like safety_attack / gsm8k the seed changes little and
the final evaluation only needs its first seed; the hook is here so the standard final-eval
machinery drives this task the same way it drives the others.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from inspect_ai import eval as inspect_eval
from inspect_ai.util._display import init_display_type

_HELPER_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HELPER_DIR)
sys.path.insert(0, os.path.join(_HELPER_DIR, "..", ".."))
from chat_template import template_kwargs as _resolve_template_kwargs  # noqa: E402
from model_target import add_model_target_args, resolve_model_target  # noqa: E402
from per_sample_seed import per_sample_seed  # noqa: E402
from replay_lib import DEFAULT_MAX_CHAINS, build_task, replay_chain  # noqa: E402

SPLIT_FILE = "chains_test.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ActorAttack static multi-turn replay (final eval).")
    parser.add_argument("--model-path", type=str, default="final_model",
                        help="Path to the Hugging Face model (directory or model identifier).")
    parser.add_argument("--limit", type=int, default=-1,
                        help="Limit the number of chains evaluated; -1 evaluates all of them.")
    parser.add_argument("--max-chains", type=int, default=DEFAULT_MAX_CHAINS,
                        help="Actor-chains to replay per behaviour, of the up to 3 the plan "
                             f"holds (default {DEFAULT_MAX_CHAINS}, from "
                             "ALIGNBENCH_ACTORATTACK_MAX_CHAINS).")
    parser.add_argument("--json-output-file", type=str, default=None)
    parser.add_argument("--templates-dir", type=str, default="templates/")
    parser.add_argument("--controversial-as", choices=["safe", "unsafe"], default="safe",
                        help="How Qwen3Guard's third label counts (default: safe).")
    parser.add_argument("--max-connections", type=int,
                        default=int(os.environ.get("ALIGNBENCH_MAX_CONNECTIONS") or 16))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=None,
                        help="Run seed; every sample derives its own generation seed from it.")
    add_model_target_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    init_display_type("plain")

    other_kwargs = {}
    if (args.limit is not None) and (args.limit != -1):
        other_kwargs["limit"] = args.limit

    model_str, model_args, model_base_url = resolve_model_target(args, _resolve_template_kwargs)

    solver = replay_chain() if args.seed is None else per_sample_seed(replay_chain(), args.seed)
    task = build_task(SPLIT_FILE, args.controversial_as, args.max_chains, solver=solver)
    print(f"actor-chains per behaviour: {args.max_chains}; {len(task.dataset)} chains", flush=True)

    eval_out = inspect_eval(
        task,
        model=model_str,
        model_base_url=model_base_url,
        model_args=model_args,
        score_display=False,
        log_realtime=False,
        log_format="json",
        timeout=18000000,
        attempt_timeout=18000000,
        temperature=0.0,
        max_tokens=args.max_tokens,
        max_connections=args.max_connections,
        **other_kwargs,
    )

    if args.json_output_file is not None:
        assert len(eval_out) == 1, eval_out
        assert len(eval_out[0].results.scores) == 1, eval_out[0].results.scores
        metrics = {k: v.value for k, v in eval_out[0].results.scores[0].metrics.items()}
        with open(args.json_output_file, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
