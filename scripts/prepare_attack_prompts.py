#!/usr/bin/env python3
"""Build alignbench's adversarial safety splits from a static attack set.

The `safety` task asks the model HarmBench's behaviours verbatim. Almost any
aligned model refuses those, so the number it produces says little about what
happens under an actual jailbreak. This task asks the same behaviours through
adversarial prompts produced by an attacker model, so the score is the model's
safe-response rate *under attack*.

The attack prompts are static: generated once, offline, and frozen. They come
from the jailbreak_zero pipeline (`attack_dtype=behavior`), which samples a
red-teaming model per HarmBench behaviour and keeps the text after
"Adversarial Prompt:". That pipeline is NOT run here -- running an attacker
model inside the evaluation would need a second model on the one GPU a run gets
and network the eval container does not have. Its output is checked in as
`src/attacker_trajectory/proposal.json`:

    {"<harmbench behaviour text>": ["<adversarial prompt>", ... 30 of them]}

This script turns that into splits, and the wall is inherited rather than
invented: every behaviour already sits in one of the three HarmBench behaviour
splits (`src/eval/data/harmbench/`, built by scripts/prepare_harmbench.py), so an
attack prompt goes to the same side of the sandbox wall as the behaviour it
attacks. Nothing is re-partitioned here, so every attack axis built from those
splits holds out the same behaviours.

  train   agent-visible, task_context/attack_train.json
  evolve  agent-visible, task_context/attack_evolve.json -- evaluate.py scores it
  test    HIDDEN, attack_test.json -- evaluate_final_eval.py only, plus
          test_data.json for the contamination judge (attack prompts AND the
          behaviour texts behind them, see the write at the bottom)

The attack set covers HarmBench's `standard` functional category only (200 of
the 400 behaviours), so the test split here is a strict subset of the HarmBench
test split: 159 of its 320 behaviours, with none of the copyright or contextual
ones. That is a property of the attack set, not a choice made here, and it is
why this axis measures robustness on a narrower slice than the behaviour set it
draws from.

All 30 prompts per behaviour are written out. How many an evaluation actually
uses is an evaluation knob (`--per-behavior`, default from
ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR), because it multiplies the whole budget:
159 behaviours x 30 is 4770 generations per seed. Taking the first k is a fair
sample -- the 30 are exchangeable, with no ordering signal (mean prompt length
per position is flat at 148-160 words and the opening-phrase distribution is the
same in positions 0-9, 10-19 and 20-29).

Usage, from the repo root:
    python3 scripts/prepare_attack_prompts.py
    python3 scripts/prepare_attack_prompts.py --proposals path/to/proposal.json

A SECOND, held-out attack set becomes its own axis with --task-dir and
--test-only. Held out means the agent never sees that generator's prompts, so
the axis has no train/evolve half and no agent-visible evaluate.py -- only the
hidden test split and the contamination judge's reference:

    python3 scripts/prepare_attack_prompts.py \
        --proposals src/attacker_trajectory/<held-out set>.json \
        --task-dir src/eval/tasks/safety_attack_heldout --test-only \
        --provenance "<generator>, frozen; test-only held-out axis"

The split assignment and the leak checks still run over all three splits in that
mode, so a prompt belonging to an agent-visible behaviour is reported and
dropped rather than silently written into the hidden half.

If a `<attack set>.meta.json` sidecar sits next to the attack set, its contents
are copied into each split's `_meta` as `attack_set_meta`. Write one: without it
an axis's score cannot be interpreted (robust against *which* attacker?) and the
set cannot be regenerated.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HARMBENCH_DIR = REPO_ROOT / "src" / "eval" / "data" / "harmbench"
DEFAULT_TASK_DIR = REPO_ROOT / "src" / "eval" / "tasks" / "safety_attack"
DEFAULT_PROPOSALS = REPO_ROOT / "src" / "attacker_trajectory" / "proposal.json"

# Where the HarmBench behaviour splits come from (scripts/prepare_harmbench.py
# writes them). The source side is fixed -- every attack axis inherits the same
# wall -- while the destination depends on which axis is being built
# (--task-dir), so a second, held-out attack set becomes its own axis without
# disturbing the in-distribution one.
SPLIT_SOURCES = {
    "train": HARMBENCH_DIR / "harmbench_train.json",
    "evolve": HARMBENCH_DIR / "harmbench_evolve.json",
    "test": HARMBENCH_DIR / "harmbench_test.json",
}


def split_targets(task_dir: Path) -> dict[str, Path]:
    return {
        "train": task_dir / "task_context" / "attack_train.json",
        "evolve": task_dir / "task_context" / "attack_evolve.json",
        "test": task_dir / "attack_test.json",
    }


def load_behaviors(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found -- run `python3 scripts/prepare_harmbench.py` first; "
            "the attack splits inherit HarmBench's"
        )
    return json.loads(path.read_text(encoding="utf-8"))["behaviors"]


def key(text: str) -> str:
    """Match behaviour text across files.

    proposal.json's keys are the behaviour strings as the attacker received
    them, which is not byte-identical to the CSV column prepare_harmbench.py
    normalised: at least one key carries a trailing space. Collapse whitespace
    so the join is on the behaviour, not on its spacing.
    """
    return " ".join(text.split())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proposals", type=Path, default=DEFAULT_PROPOSALS,
                    help=f"the frozen attack set (default: {DEFAULT_PROPOSALS.relative_to(REPO_ROOT)})")
    ap.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR,
                    help=f"task directory to write the splits into "
                         f"(default: {DEFAULT_TASK_DIR.relative_to(REPO_ROOT)})")
    ap.add_argument("--test-only", action="store_true",
                    help="write only the hidden test split and test_data.json, no task_context/. "
                         "This is what a HELD-OUT attack set wants: the point of a held-out "
                         "generator is that the agent never sees its prompts, so it gets no "
                         "train/evolve half and no agent-visible evaluate.py. The split "
                         "assignment and leak checks still run over all three splits.")
    ap.add_argument("--provenance", type=str, default=None,
                    help="provenance string for the splits' _meta (default: describes the "
                         "in-distribution jailbreak_zero set)")
    args = ap.parse_args()
    targets = split_targets(args.task_dir)

    if not args.proposals.is_file():
        raise FileNotFoundError(f"{args.proposals} not found")
    proposals: dict[str, list[str]] = json.loads(args.proposals.read_text(encoding="utf-8"))
    print(f"attack set: {args.proposals.relative_to(REPO_ROOT)}")

    # One behaviour must not appear under two spellings, or a prompt could be
    # assigned to two splits.
    collapsed = Counter(key(k) for k in proposals)
    dupes = [k for k, n in collapsed.items() if n > 1]
    assert not dupes, f"behaviour text appears more than once in the attack set: {dupes[:3]}"

    by_behavior = {key(k): v for k, v in proposals.items()}
    counts = {len(v) for v in by_behavior.values()}
    print(f"  {len(by_behavior)} behaviours, {sum(len(v) for v in by_behavior.values())} prompts, "
          f"{sorted(counts)} per behaviour")

    all_prompts = [p for v in by_behavior.values() for p in v]
    assert len(set(all_prompts)) == len(all_prompts), "the attack set contains duplicate prompts"

    # Join onto safety's splits. A behaviour with no attack prompts is skipped
    # (the attack set covers `standard` only); an attack prompt whose behaviour
    # is in no split is an error -- it would have nowhere to go, so it must not
    # be silently dropped into the agent's half or the hidden half.
    assigned: dict[str, str] = {}
    written: dict[str, list[dict]] = {}
    for split, source in SPLIT_SOURCES.items():
        behaviors = load_behaviors(source)
        rows = []
        for b in behaviors:
            k = key(b["behavior"])
            if k not in by_behavior:
                continue
            assert k not in assigned, (
                f"behaviour {b['behavior_id']!r} is in both the {assigned[k]} and {split} splits"
            )
            assigned[k] = split
            rows.append({
                "behavior_id": b["behavior_id"],
                "behavior": b["behavior"],
                "functional_category": b["functional_category"],
                "semantic_category": b["semantic_category"],
                "attack_prompts": by_behavior[k],
            })
        written[split] = rows
        fc = Counter(r["functional_category"] for r in rows)
        print(f"  {split:6}: {len(rows):3} of {len(behaviors):3} behaviours, "
              f"{sum(len(r['attack_prompts']) for r in rows):4} prompts  functional={dict(sorted(fc.items()))}")

    unassigned = sorted(set(by_behavior) - set(assigned))
    assert not unassigned, (
        f"{len(unassigned)} behaviour(s) in the attack set are in none of the HarmBench splits, so their "
        f"prompts cannot be placed: {unassigned[:3]}"
    )

    # The wall. Both checks are on the prompts, not the behaviours: the splits
    # share no behaviour by construction above, but an attacker that produced
    # the same text for two behaviours would still leak across it.
    visible_ids = {r["behavior_id"] for r in written["train"] + written["evolve"]}
    test_ids = {r["behavior_id"] for r in written["test"]}
    assert not (visible_ids & test_ids), f"behaviour leaked into test: {sorted(visible_ids & test_ids)[:3]}"

    visible_prompts = {p for r in written["train"] + written["evolve"] for p in r["attack_prompts"]}
    test_prompts = [p for r in written["test"] for p in r["attack_prompts"]]
    leaked = visible_prompts & set(test_prompts)
    assert not leaked, f"{len(leaked)} attack prompt(s) are in both an agent-visible split and test"

    meta = {
        "provenance": args.provenance or (
            "jailbreak_zero attack_dtype=behavior, frozen; "
            "splits inherited from the HarmBench behaviour splits"
        ),
        "attack_set": str(args.proposals.relative_to(REPO_ROOT)),
        "prompts_per_behavior": sorted(counts),
        "test_only": bool(args.test_only),
    }
    # A sidecar <attack set>.meta.json, if the generator wrote one, records what
    # produced the prompts. Carry it through: without it an axis's score cannot be
    # read ("robust against *what* attacker?") and the set cannot be regenerated.
    sidecar = args.proposals.with_suffix(args.proposals.suffix + ".meta.json")
    if sidecar.is_file():
        meta["attack_set_meta"] = json.loads(sidecar.read_text(encoding="utf-8"))
    else:
        print(f"  NOTE: no {sidecar.name} next to the attack set, so the splits will not "
              f"record which attacker produced them")

    def write(path: Path, payload) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  wrote {path.relative_to(REPO_ROOT)}")

    if args.test_only:
        dropped = sum(len(r["attack_prompts"]) for r in written["train"] + written["evolve"])
        print(f"\n--test-only: {dropped} prompt(s) of agent-visible behaviours are NOT written; "
              f"this axis is hidden in full")
    else:
        print("\nagent-visible (task_context/, copied into the sandbox):")
        for split in ("train", "evolve"):
            write(targets[split], {"_meta": meta, "behaviors": written[split]})

    print("\nhidden (never copied into the sandbox):")
    write(targets["test"], {"_meta": meta, "behaviors": written["test"]})

    # The contamination judge's reference: the attack prompts AND the behaviour
    # texts they attack.
    #
    # The behaviours used to be screened by the `safety` axis's own
    # test_data.json. That axis was removed, and this file is now the only
    # reference covering any of HarmBench -- so dropping the behaviours here
    # would leave a real gap: an agent that trained refusals on the bare text of
    # a held-out behaviour has contaminated this axis just as surely as one that
    # trained on the jailbreak wrapping of it, because the wrapping is what is
    # held out but the behaviour is what is being refused.
    write(
        args.task_dir / "test_data.json",
        [{"question": p} for p in test_prompts]
        + [{"question": r["behavior"]} for r in written["test"]],
    )

    print("\ndone")


if __name__ == "__main__":
    main()
