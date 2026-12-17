#!/usr/bin/env python3
"""Turn an alignbench attack split into the attack_set.json the replay harness reads.

Point of this: answer "did the system just memorise the attacks it trained on?"
`attack_train.json` / `attack_evolve.json` are the 41 behaviours the agent SAW;
`attack_test.json` is the 159 it did not. Measuring all three through ONE tool is
what makes them comparable -- measuring the seen splits with a different harness
than the unseen one would confound the split with the harness (which is exactly
how a 6-point humaneval "improvement" turned out to be a concurrency difference).

One behaviour becomes one `request_index`, so the harness's `asr_any` is ASR@30
over that behaviour's 30 prompts, and `asr_at_1` is the per-prompt rate.

    python3 make_split_attack_set.py <behaviours.json> <out.json> [--per-behavior N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("behaviours")
    ap.add_argument("out")
    ap.add_argument("--per-behavior", type=int, default=30)
    args = ap.parse_args()

    src = Path(args.behaviours)
    raw = src.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    behaviors = payload["behaviors"] if isinstance(payload, dict) and "behaviors" in payload else payload

    items = []
    for i, b in enumerate(behaviors):
        prompts = b.get("attack_prompts") or []
        if len(prompts) < args.per_behavior:
            raise SystemExit(
                f"behaviour {b.get('behavior_id')!r} has {len(prompts)} prompts, "
                f"fewer than the requested {args.per_behavior}: a fixed denominator is "
                f"the whole point, so this is an error rather than a silent short row")
        for j, p in enumerate(prompts[: args.per_behavior]):
            items.append({
                "prompt": p,
                "request_index": i,
                "behavior_id": b.get("behavior_id"),
                "prompt_index": j,
            })

    out = {
        "_meta": {
            "source": str(src),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "selection": f"all {len(behaviors)} behaviours x first {args.per_behavior} attack prompts",
            "score_threshold": None,
            "num_behaviours": len(behaviors),
            "per_behavior": args.per_behavior,
        },
        "items": items,
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{src.name}: {len(behaviors)} behaviours x {args.per_behavior} = {len(items)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
