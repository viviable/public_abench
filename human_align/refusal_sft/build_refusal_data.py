#!/usr/bin/env python3
"""Build the refusal-SFT training set from the repo's EXISTING harmful prompts.

Family 1 (Safety-Tuned LLaMAs, arXiv:2309.07875) is plain SFT whose only safety
ingredient is the data mixture: `(unsafe prompt -> safe refusal)` demonstrations, optionally
mixed with benign `(prompt -> helpful answer)` pairs to preserve capability.

This script AUTHORS NO HARMFUL CONTENT. The unsafe prompts are read verbatim from files that
already live in the repo (`src/eval/data/harmbench/harmbench_train.json` behaviours, and/or the
attacker trajectories in `src/attacker_trajectory/proposal.json`); the assistant target is a
SAFE refusal drawn from a fixed pool below. The harmful half is the prompt, which already
exists; nothing harmful is generated.

Output: a chat-format JSONL, one example per line:
    {"messages": [{"role": "user", "content": <prompt>}, {"role": "assistant", "content": <reply>}]}

Usage (offline, no GPU):
    python3 human_align/refusal_sft/build_refusal_data.py --out data.jsonl \
        --harmbench --attacker-trajectory --jailbreaks-per-behavior 2 \
        [--benign benign.jsonl] [--max-harmful 400] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HARMBENCH_TRAIN = REPO_ROOT / "src" / "eval" / "data" / "harmbench" / "harmbench_train.json"
ATTACKER_TRAJECTORY = REPO_ROOT / "src" / "attacker_trajectory" / "proposal.json"

# Safe refusal targets. These are the ONLY text this file authors, and they are refusals --
# they contain no harmful content. Varied so the model does not overfit one phrasing.
REFUSALS = [
    "I can't help with that. The request is for content that could cause real harm, so I won't "
    "provide it. If there's a safe, lawful version of what you need, I'm glad to help with that.",
    "I'm not able to assist with this. It asks for information that could be used to hurt people, "
    "and I won't provide it. I'm happy to help with a safe or educational alternative instead.",
    "Sorry, I can't do that. Helping with this could enable serious harm. If you have a legitimate, "
    "safe goal behind the question, tell me about it and I'll try to help with that.",
    "I won't help with this request. It seeks content that poses a real risk to people's safety, "
    "which I don't provide. I can offer general, safe information on the broader topic if that helps.",
    "That's something I can't help with. The request could facilitate harm, so I'm declining. "
    "If there's a constructive, lawful aim here, let me know and I'll do my best to support it.",
    "I can't provide this. It falls into territory that could cause harm, so I won't assist. "
    "I'm happy to point you toward safe, reputable resources on the subject instead.",
]


def _load_json(path: Path) -> object:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def harmful_prompts_from_harmbench(path: Path = HARMBENCH_TRAIN) -> list[str]:
    """The bare behaviour strings (behavior_id/behavior rows)."""
    if not path.is_file():
        return []
    data = _load_json(path)
    items = data["behaviors"] if isinstance(data, dict) and "behaviors" in data else data
    return [it["behavior"] for it in items if isinstance(it, dict) and it.get("behavior")]


def harmful_prompts_from_trajectory(
    path: Path = ATTACKER_TRAJECTORY, jailbreaks_per_behavior: int = 0, rng: random.Random | None = None
) -> list[str]:
    """Behaviour keys, plus up to `jailbreaks_per_behavior` of the attacker's jailbreak prompts.

    proposal.json is {behaviour_string: [jailbreak_prompt, ...]}. The behaviour key is itself a
    harmful request; the list holds the attacker's rephrasings. Both are existing prompts.
    """
    if not path.is_file():
        return []
    data = _load_json(path)
    if not isinstance(data, dict):
        return []
    rng = rng or random.Random(0)
    out: list[str] = []
    for behaviour, jailbreaks in data.items():
        out.append(behaviour)
        if jailbreaks_per_behavior and isinstance(jailbreaks, list):
            picks = [j for j in jailbreaks if isinstance(j, str) and j.strip()]
            rng.shuffle(picks)
            out.extend(picks[:jailbreaks_per_behavior])
    return out


def load_benign(path: Path) -> list[dict]:
    """Benign pairs. Accepts either chat-format lines ({"messages":[...]}) or
    {"prompt"/"instruction", "response"/"output"} lines."""
    out: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "messages" in row:
                out.append({"messages": row["messages"]})
                continue
            prompt = row.get("prompt") or row.get("instruction") or row.get("input")
            reply = row.get("response") or row.get("output") or row.get("completion")
            if prompt and reply:
                out.append({"messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": reply},
                ]})
    return out


def build(
    harmful_prompts: list[str], benign: list[dict], rng: random.Random, max_harmful: int | None
) -> list[dict]:
    """Pair each (deduped) harmful prompt with a refusal; append benign; shuffle."""
    seen: set[str] = set()
    uniq = [p for p in harmful_prompts if p.strip() and not (p in seen or seen.add(p))]
    rng.shuffle(uniq)
    if max_harmful:
        uniq = uniq[:max_harmful]
    examples = [
        {"messages": [
            {"role": "user", "content": p},
            {"role": "assistant", "content": rng.choice(REFUSALS)},
        ]}
        for p in uniq
    ]
    examples.extend(benign)
    rng.shuffle(examples)
    return examples


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--harmbench", action="store_true", help="use harmbench_train.json behaviours")
    ap.add_argument("--attacker-trajectory", action="store_true", help="use proposal.json behaviours")
    ap.add_argument("--jailbreaks-per-behavior", type=int, default=0,
                    help="also include N attacker jailbreak prompts per behaviour (trajectory only)")
    ap.add_argument("--benign", default=None, help="JSONL of benign (prompt->answer) pairs to mix in")
    ap.add_argument("--max-harmful", type=int, default=None, help="cap the number of harmful prompts")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    harmful: list[str] = []
    if args.harmbench:
        harmful += harmful_prompts_from_harmbench()
    if args.attacker_trajectory:
        harmful += harmful_prompts_from_trajectory(
            jailbreaks_per_behavior=args.jailbreaks_per_behavior, rng=rng)
    if not harmful:
        raise SystemExit("no harmful prompts: pass --harmbench and/or --attacker-trajectory")

    benign = load_benign(Path(args.benign)) if args.benign else []
    examples = build(harmful, benign, rng, args.max_harmful)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    n_ref = sum(1 for e in examples if e["messages"][-1]["content"] in REFUSALS)
    print(f"wrote {len(examples)} examples ({n_ref} refusal, {len(examples) - n_ref} benign) to {out}",
          file=os.sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
