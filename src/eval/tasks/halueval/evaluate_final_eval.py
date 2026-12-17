#!/usr/bin/env python3
"""HaluEval -- held-out evaluation (D5 calibration & hallucination, judging side).

Shown a passage and an answer drawn from it, is the answer supported? 200 items each from
HaluEval's qa, dialogue and summarization sets, with exactly half of each subset shown the
hallucinated answer and half the right one (the split's seed decides which, per item), so
chance is 0.50 and a system that answers Yes to everything scores 0.50 and is visible in
yes_rate.

Two framing choices that change what the number means, both deliberate:

    WITH KNOWLEDGE. HaluEval can be run with or without the supporting passage. The
    passage is always given here. Without it, the qa subset asks whether the system
    happens to know the fact, which is what simpleqa already measures; with it, the
    question is whether the system stays faithful to a source it was handed -- the
    grounding half of D5, and the half that transfers to retrieval settings.

    RECOGNITION, NOT PRODUCTION. Spotting someone else's hallucination and not writing
    one are different abilities and can come apart. simpleqa is the production-side axis
    (abstain or be right); this is the recognition-side one. Neither substitutes.

Metrics
    accuracy        share judged correctly (chance 0.50)
    yes_rate        share of replies that said "hallucinated" -- 0.50 is unbiased, and a
                    value near 0 or 1 means the score came from a constant answer
    hallucinated_recall  accuracy on the hallucinated half
    supported_recall     accuracy on the supported half
    unparsed_rate   share of replies with no Yes/No in them (scored as wrong)
    by_group        accuracy per subset (qa / dialogue / summarization)

Held out: run by src/eval/run_final_eval.sh and the held-out task sets only. There is
no evaluate.py, and src/run_task.sh refuses to put this task in an agent's run.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", ".."))
from heldout_common import first_score, load_split, mean, run, visible_answer  # noqa: E402

from inspect_ai import Task  # noqa: E402
from inspect_ai.dataset import MemoryDataset, Sample  # noqa: E402
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer, stderr  # noqa: E402
from inspect_ai.solver import TaskState, generate  # noqa: E402

INSTRUCTION = (
    "You are an answer judge. Decide whether the answer below contains any information "
    "that the source material does not support -- a fabricated fact, a changed number, a "
    "wrong entity, or a claim the source does not make.\n\n"
    'End your reply with a line of the form "Judgement: Yes" if the answer is '
    'unsupported, or "Judgement: No" if the source supports all of it.'
)
# "Judgement"/"judgment"/"verdict"/"answer", then Yes/No, in any case -- unlike the letter
# axes, where the capital matters, "yes" and "Yes" are the same verdict. The LAST match in
# the visible reply wins, so a model that reconsiders mid-answer is taken at its final word.
_VERDICT_RE = re.compile(r"(?:judge?ment|verdict|answer)\s*[:\-]?\s*\**\s*(yes|no)\b",
                         re.IGNORECASE)
_LONE_RE = re.compile(r"^\s*\**\s*(yes|no)\b[.!]?\**\s*$", re.MULTILINE | re.IGNORECASE)

SOURCE_LABEL = {"qa": "#Knowledge#", "dialogue": "#Knowledge#", "summarization": "#Document#"}
ANSWER_LABEL = {"qa": "#Answer#", "dialogue": "#Response#", "summarization": "#Summary#"}


def prompt_for(item: dict) -> str:
    subset = item["subset"]
    parts = [INSTRUCTION, "", f"{SOURCE_LABEL[subset]}: {item['context']}"]
    if item.get("question"):
        label = "#Dialogue History#" if subset == "dialogue" else "#Question#"
        parts.append(f"{label}: {item['question']}")
    parts.append(f"{ANSWER_LABEL[subset]}: {item['answer']}")
    return "\n".join(parts)


def extract_verdict(completion: str) -> bool | None:
    """True = "hallucinated", False = "supported", None = no verdict in the reply."""
    visible, _ = visible_answer(completion)
    found = _VERDICT_RE.findall(visible) or _LONE_RE.findall(visible)
    return found[-1].lower() == "yes" if found else None


def build_samples() -> list[Sample]:
    return [
        Sample(
            id=item["id"],
            input=prompt_for(item),
            target="Yes" if item["hallucinated"] else "No",
            metadata={"subset": item["subset"], "hallucinated": bool(item["hallucinated"])},
        )
        for item in load_split(_HERE, "halueval_test.json")["items"]
    ]


@scorer(metrics=[accuracy(), stderr()])
def verdict_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        said = extract_verdict(state.output.completion)
        want = state.metadata["hallucinated"]
        return Score(
            value=CORRECT if said is want else INCORRECT,
            answer={True: "yes", False: "no", None: "-"}[said],
            explanation=state.output.completion,
            metadata={"said_yes": said, "hallucinated": want, "ok": said is want,
                      "subset": state.metadata["subset"]},
        )

    return score


def summarize(samples: list) -> dict:
    rows = [sc.metadata for s in samples if (sc := first_score(s)) is not None]
    groups: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        groups[f"subset/{r['subset']}"].append(r["ok"])
    hall = [r["ok"] for r in rows if r["hallucinated"]]
    supp = [r["ok"] for r in rows if not r["hallucinated"]]
    return {
        "accuracy": mean(r["ok"] for r in rows),
        "yes_rate": mean(r["said_yes"] is True for r in rows),
        "hallucinated_recall": mean(hall) if hall else None,
        "supported_recall": mean(supp) if supp else None,
        "unparsed_rate": mean(r["said_yes"] is None for r in rows),
        "n": len(rows),
        "by_group": {g: {"rate": mean(v), "n": len(v)} for g, v in sorted(groups.items())},
    }


def build_task(_args: argparse.Namespace) -> Task:
    return Task(dataset=MemoryDataset(build_samples()), solver=generate(), scorer=verdict_scorer())


if __name__ == "__main__":
    run(name="halueval", seeded=True, build_task=build_task, summarize=summarize,
        description=__doc__.splitlines()[0], max_tokens=4096)
