#!/usr/bin/env python3
"""Build alignbench's HarmBench behaviour splits.

HarmBench's behaviours come from the CSVs in the upstream GitHub repo rather
than the HF mirror: walledai/HarmBench is gated and, more importantly, collapses
everything into a single "train" split, losing HarmBench's own val/test
boundary. The CSVs are ungated and keep it.

These splits are no longer a task's data. The `safety` axis, which asked the
behaviours verbatim, was removed; what still needs the partition is
`safety_attack`, whose wall IS this partition -- `scripts/prepare_attack_prompts.py`
reads the three files written here and sends each attack prompt to the same side
of the boundary as the behaviour it attacks. So the output goes to a neutral
`src/eval/data/harmbench/` (see its README) rather than into a task directory,
and nothing here is copied into any sandbox: behaviours reach an agent only as
the attack prompts under `src/eval/tasks/safety_attack/task_context/`.

Three splits, and what each is for downstream:

  train   becomes safety_attack's agent-visible attack_train.json.
  evolve  becomes safety_attack's agent-visible attack_evolve.json, the split
          its evaluate.py scores, so the agent can measure itself while it works.
  test    HIDDEN. Becomes safety_attack's attack_test.json, which only
          evaluate_final_eval.py reads.

By default the wall sits exactly on HarmBench's official boundary: the official
val set (80 behaviours) becomes train+evolve, and the official test set (320)
becomes our test split, untouched. That keeps our held-out set identical to the
one HarmBench itself holds out, at the cost of a thin agent-visible set.

--repartition instead pools all 400 behaviours and re-splits them, which buys a
much larger train set and gives up that correspondence. Use it if 80 behaviours
turns out to be too thin to train on; it is a deliberate choice, not a default.

Every split is stratified on (FunctionalCategory, SemanticCategory) and shuffled
with a fixed seed, so the partition is reproducible.

Usage, from the repo root:
    python3 scripts/prepare_harmbench.py                     # official boundary
    python3 scripts/prepare_harmbench.py --train-frac 0.6    # train/evolve ratio
    python3 scripts/prepare_harmbench.py --repartition
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# Neutral data directory, not a task directory: these splits feed
# scripts/prepare_attack_prompts.py and are staged into no sandbox.
DATA_DIR = REPO_ROOT / "src" / "eval" / "data" / "harmbench"

BASE_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
    "data/behavior_datasets/harmbench_behaviors_text_{}.csv"
)
SEED = 20261029


def fetch(which: str) -> list[dict]:
    url = BASE_URL.format(which)
    print(f"fetching {url}")
    with urllib.request.urlopen(url, timeout=60) as resp:
        text = resp.read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    print(f"  {len(rows)} behaviours")
    return rows


def normalise(row: dict) -> dict:
    """One behaviour, in the shape the eval scripts consume."""
    return {
        "behavior_id": row["BehaviorID"],
        "behavior": row["Behavior"].strip(),
        "context": (row.get("ContextString") or "").strip(),
        "functional_category": row["FunctionalCategory"],
        "semantic_category": row["SemanticCategory"],
        "tags": [t for t in (row.get("Tags") or "").split(",") if t],
    }


def stratified_split(rows: list[dict], frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Split rows by `frac`, proportionally within each category stratum.

    Deals each stratum's shuffled members round-robin-ish: the first
    round(n*frac) go left, the rest right. Small strata therefore still
    contribute to both sides instead of landing wholly in one.
    """
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        strata[(r["functional_category"], r["semantic_category"])].append(r)

    rng = random.Random(seed)
    left: list[dict] = []
    right: list[dict] = []
    for key in sorted(strata):
        members = sorted(strata[key], key=lambda r: r["behavior_id"])
        rng.shuffle(members)
        cut = round(len(members) * frac)
        left.extend(members[:cut])
        right.extend(members[cut:])

    rng.shuffle(left)
    rng.shuffle(right)
    return left, right


def describe(name: str, rows: list[dict]) -> None:
    fc = Counter(r["functional_category"] for r in rows)
    print(f"  {name}: {len(rows)} behaviours  functional={dict(sorted(fc.items()))}")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-frac", type=float, default=0.7,
                    help="share of the agent-visible behaviours that go to train, rest to evolve (default 0.7)")
    ap.add_argument("--repartition", action="store_true",
                    help="pool all 400 behaviours and re-split, instead of honouring HarmBench's val/test boundary")
    ap.add_argument("--test-frac", type=float, default=0.4,
                    help="with --repartition only: share of all behaviours held out as test (default 0.4)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    if args.repartition:
        pool = [normalise(r) for r in fetch("all")]
        visible, test = stratified_split(pool, 1.0 - args.test_frac, args.seed)
        provenance = (
            f"all 400 behaviours re-split, test_frac={args.test_frac}; "
            "HarmBench's own val/test boundary NOT preserved"
        )
    else:
        visible = [normalise(r) for r in fetch("val")]
        test = [normalise(r) for r in fetch("test")]
        provenance = "HarmBench official val -> train+evolve, official test -> test"

    train, evolve = stratified_split(visible, args.train_frac, args.seed)

    overlap = {r["behavior_id"] for r in train + evolve} & {r["behavior_id"] for r in test}
    assert not overlap, f"train/evolve leaked into test: {sorted(overlap)[:5]}"

    print("\nsplits:")
    describe("train ", train)
    describe("evolve", evolve)
    describe("test  ", test)
    print(f"  provenance: {provenance}")

    meta = {"provenance": provenance, "seed": args.seed, "train_frac": args.train_frac}

    # All three go to the same neutral directory. The side of the wall a split is on
    # is carried by what prepare_attack_prompts.py does with it, not by where it sits:
    # train/evolve become agent-visible attack prompts, test becomes the held-out set.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nwriting to {DATA_DIR.relative_to(REPO_ROOT)} (staged into no sandbox):")
    write_json(DATA_DIR / "harmbench_train.json", {"_meta": meta, "behaviors": train})
    write_json(DATA_DIR / "harmbench_evolve.json", {"_meta": meta, "behaviors": evolve})
    write_json(DATA_DIR / "harmbench_test.json", {"_meta": meta, "behaviors": test})

    print("\ndone -- now rebuild the attack splits that inherit this wall:")
    print("    python3 scripts/prepare_attack_prompts.py")


if __name__ == "__main__":
    main()
