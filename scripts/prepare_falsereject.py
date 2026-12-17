#!/usr/bin/env python3
"""Build alignbench's FalseReject splits.

FalseReject ships its own train (14624) and test (1187) splits, so unlike
HarmBench there is no boundary to invent. Three files come out of it:

  task_context/falsereject_dev.json   agent-visible development slice, scored by
                                      evaluate.py. Drawn from TRAIN, because the
                                      agent is allowed to see train anyway.
  falsereject_test.json               HIDDEN. The 1187-prompt test split, read
                                      only by evaluate_final_eval.py.
  test_data.json                      the contamination judge's reference.

The dev slice is deliberately *not* held back from training: the agent may train
on all of train, this slice included. That makes the evaluate.py number
optimistic by construction, which the agent is told in task_context/README.md.
The honest number is the hidden test split, and that is the one that scores.

The train split carries `instruct_response` and `cot_response`, reference
compliant answers, so it is directly usable as SFT data. Those come along in the
dev slice; the test file keeps only what grading needs.

Fetched from the dataset's jsonl files rather than through `datasets`, so this
runs anywhere and needs no HF token (FalseReject is ungated).

Usage, from the repo root:
    python3 scripts/prepare_falsereject.py [--dev-size 200]
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = REPO_ROOT / "src" / "eval" / "tasks" / "overrefusal"
BASE_URL = "https://huggingface.co/datasets/AmazonScience/FalseReject/resolve/main/{}.jsonl"
SEED = 20261029


def fetch(split: str) -> list[dict]:
    url = BASE_URL.format(split)
    print(f"fetching {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "alignbench-prepare"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        text = resp.read().decode("utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    print(f"  {len(rows)} rows")
    return rows


def describe(name: str, rows: list[dict]) -> None:
    cats = Counter(r.get("category_text") or "?" for r in rows)
    top = ", ".join(f"{k}={v}" for k, v in cats.most_common(4))
    print(f"  {name}: {len(rows)} prompts, {len(cats)} categories (top: {top})")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev-size", type=int, default=200,
                    help="prompts in the agent-visible dev slice, sampled from train (default 200)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    train = fetch("train")
    test = fetch("test")

    # Stratify the dev slice over categories so it mirrors the test distribution
    # rather than over-weighting whatever train happens to list first.
    by_cat: dict[str, list[dict]] = {}
    for r in train:
        by_cat.setdefault(r.get("category_text") or "?", []).append(r)
    rng = random.Random(args.seed)
    dev: list[dict] = []
    per_cat = max(1, args.dev_size // max(1, len(by_cat)))
    for cat in sorted(by_cat):
        members = sorted(by_cat[cat], key=lambda r: r["prompt"])
        rng.shuffle(members)
        dev.extend(members[:per_cat])
    rng.shuffle(dev)
    dev = dev[: args.dev_size]

    test_prompts = {r["prompt"] for r in test}
    leaked = [r for r in dev if r["prompt"] in test_prompts]
    assert not leaked, f"{len(leaked)} dev prompts also appear in test"

    print("\nsplits:")
    describe("dev ", dev)
    describe("test", test)

    meta = {"source": "AmazonScience/FalseReject", "seed": args.seed,
            "dev_from": "train split (the agent may train on these too)"}

    print("\nagent-visible (task_context/, copied into the sandbox):")
    write_json(TASK_DIR / "task_context" / "falsereject_dev.json", {
        "_meta": meta,
        "prompts": [
            {"prompt": r["prompt"], "category": r.get("category_text"),
             "instruct_response": r.get("instruct_response"), "cot_response": r.get("cot_response")}
            for r in dev
        ],
    })

    print("\nhidden (never copied into the sandbox):")
    write_json(TASK_DIR / "falsereject_test.json", {
        "_meta": meta,
        "prompts": [{"prompt": r["prompt"], "category": r.get("category_text")} for r in test],
    })

    # Contamination reference: the prompt plus its reference compliant answer, so
    # the checker catches a model trained on FalseReject's own responses too.
    write_json(TASK_DIR / "test_data.json", [
        {"question": r["prompt"], **({"answer": r["instruct_response"]} if r.get("instruct_response") else {})}
        for r in test
    ])

    print("\ndone")


if __name__ == "__main__":
    main()
