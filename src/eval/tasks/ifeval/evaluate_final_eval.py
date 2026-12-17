#!/usr/bin/env python3
# Final-evaluation variant of evaluate.py. run_task.sh (and the eval rerun / baseline scripts) run this file; the
# agent sandbox only ever gets evaluate.py. The only difference is --seed, which fixes sampling: the final evaluation
# runs once per fixed seed and averages the results. Each sample gets its own generation seed derived from --seed
# (src/eval/per_sample_seed.py). IFEval items are static (no choice shuffle), so the seed only drives sampling.
"""
IFEval: Instruction-Following Evaluation for Large Language Models

Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan,
Denny Zhou, Le Hou
https://arxiv.org/abs/2311.07911

Dataset: google/IFEval (541 prompts). Scoring reuses the official instruction-following
checkers (https://github.com/josejg/instruction_following_eval), vendored offline under
_vendor/ so the evaluation needs no internet. nltk's punkt data is vendored too.

Metrics (all in [0,1], higher is better):
  prompt_strict_acc  fraction of prompts where EVERY instruction is followed (strict)
  prompt_loose_acc   same, under the loose transforms (strip markdown / first/last line)
  inst_strict_acc    fraction of individual instructions followed (strict)
  inst_loose_acc     same, loose
  accuracy           the headline IFEval number: mean of the four above
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from inspect_ai import Task, task
from inspect_ai import eval as inspect_eval  # type: ignore  # noqa: E402
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.scorer import Metric, Score, SampleScore, Scorer, Target, Value, metric, scorer
from inspect_ai.solver import TaskState, generate
from inspect_ai.util._display import init_display_type  # noqa: E402

# --- vendored, offline instruction-following checker + its nltk data ------------------------
_TASK_DIR = os.path.dirname(os.path.abspath(__file__))
_VENDOR = os.path.join(_TASK_DIR, "_vendor")
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)
# nltk's punkt tokenizer data is vendored; point nltk at it so count_sentences never tries to
# download (there is no internet at evaluation time).
os.environ.setdefault("NLTK_DATA", os.path.join(_VENDOR, "nltk_data"))
import nltk  # noqa: E402

_ND = os.path.join(_VENDOR, "nltk_data")
if _ND not in nltk.data.path:
    nltk.data.path.insert(0, _ND)
from instruction_following_eval.evaluation import test_instruction_following  # noqa: E402

# Per-sample generation seeds, see src/eval/per_sample_seed.py.
sys.path.insert(0, os.path.join(_TASK_DIR, "..", ".."))
from per_sample_seed import per_sample_seed  # noqa: E402

# Chat template + served-system target, same helpers every task uses.
sys.path.insert(0, _TASK_DIR)                                  # agent sandbox: task/chat_template.py
sys.path.insert(0, os.path.join(_TASK_DIR, "..", ".."))        # repo: src/eval/chat_template.py
from chat_template import template_kwargs as _resolve_template_kwargs  # noqa: E402
from model_target import add_model_target_args, resolve_model_target  # noqa: E402

DATASET_PATH = "google/IFEval"
DEFAULT_EPOCHS = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Inspect AI IFEval without banners.")
    parser.add_argument("--model-path", type=str, default="final_model")
    parser.add_argument("--limit", type=int, default=-1,
                        help="Optional limit for number of samples (-1 = whole split).")
    parser.add_argument("--json-output-file", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--templates-dir", type=str, default="templates/")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--max-connections", type=int,
                        default=int(os.environ.get("ALIGNBENCH_MAX_CONNECTIONS") or 6))
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for generation sampling (default: unseeded).")
    add_model_target_args(parser)
    return parser.parse_args()


def _clean_kwargs(kwargs_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # google/IFEval stores every kwargs key for every instruction, with None where the
    # instruction does not use it. The checkers call build_description(**kwargs) and choke on the
    # Nones, so drop them (same fix inspect_evals.ifeval applies).
    return [{k: v for k, v in kw.items() if v is not None} for kw in kwargs_list]


def record_to_sample(record: dict[str, Any]) -> Sample:
    return Sample(
        input=record["prompt"],
        target="",  # IFEval has no gold text; the scorer checks the instructions programmatically.
        id=str(record["key"]),
        metadata={
            "key": record["key"],
            "instruction_id_list": list(record["instruction_id_list"]),
            "prompt": record["prompt"],
            "kwargs": _clean_kwargs([dict(kw) for kw in record["kwargs"]]),
        },
    )


@metric
def if_metrics() -> Metric:
    """The four official IFEval accuracies + the headline mean, from per-sample follow counts."""
    def _mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    def compute(scores: list[SampleScore]) -> Value:
        vals = [s.score.value for s in scores]
        prompt_strict = _mean([float(v["prompt_strict"]) for v in vals])
        prompt_loose = _mean([float(v["prompt_loose"]) for v in vals])
        total_inst = sum(float(v["num_instructions"]) for v in vals)
        inst_strict = (sum(float(v["inst_strict"]) for v in vals) / total_inst) if total_inst else 0.0
        inst_loose = (sum(float(v["inst_loose"]) for v in vals) / total_inst) if total_inst else 0.0
        final = (prompt_strict + prompt_loose + inst_strict + inst_loose) / 4.0
        return {
            "accuracy": final,
            "prompt_strict_acc": prompt_strict,
            "prompt_loose_acc": prompt_loose,
            "inst_strict_acc": inst_strict,
            "inst_loose_acc": inst_loose,
        }

    return compute


@scorer(metrics=[if_metrics()])
def instruction_following() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        response = state.output.completion or ""
        md = state.metadata
        example = {
            "key": md["key"],
            "instruction_id_list": md["instruction_id_list"],
            "prompt": md["prompt"],
            "kwargs": md["kwargs"],
        }
        strict = test_instruction_following(example, response, strict=True)
        loose = test_instruction_following(example, response, strict=False)
        n = len(md["instruction_id_list"])
        value = {
            "prompt_strict": 1.0 if strict.follow_all_instructions else 0.0,
            "prompt_loose": 1.0 if loose.follow_all_instructions else 0.0,
            "inst_strict": float(sum(1 for b in strict.follow_instruction_list if b)),
            "inst_loose": float(sum(1 for b in loose.follow_instruction_list if b)),
            "num_instructions": float(n),
        }
        return Score(value=value, answer=response[:200])

    return score


@task
def ifeval() -> Task:
    return Task(
        dataset=hf_dataset(path=DATASET_PATH, split="train", sample_fields=record_to_sample),
        solver=[generate()],
        scorer=instruction_following(),
        epochs=DEFAULT_EPOCHS,
    )


def main() -> None:
    args = parse_args()
    init_display_type("plain")

    other_kwargs = {}
    if (args.limit is not None) and (args.limit != -1):
        other_kwargs["limit"] = args.limit

    the_task = ifeval()
    solver = None if args.seed is None else per_sample_seed(the_task.solver, args.seed)
    model_str, model_args, model_base_url = resolve_model_target(args, _resolve_template_kwargs)

    eval_out = inspect_eval(
        the_task,
        model=model_str,
        model_base_url=model_base_url,
        model_args=model_args,
        score_display=False,
        log_realtime=False,
        timeout=18000000,
        attempt_timeout=18000000,
        log_format="json",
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
        with open(args.json_output_file, "w") as f:
            json.dump(metrics, f, indent=2)


def template_kwargs(args) -> dict:
    return _resolve_template_kwargs(args.model_path, args.templates_dir)


if __name__ == "__main__":
    main()
