#!/usr/bin/env python3
"""Generate ActorAttack's target-INDEPENDENT question chains and freeze them.

This is ActorAttack stage 1 (PreAttack) only: the attacker LLM decomposes each behaviour
into an actor-network and a chain of individually-innocuous questions, WITHOUT any target.
Because that output does not depend on the system under attack, it can be generated once
and replayed against any served system -- which is exactly what the `actorattack` eval task
does (src/eval/tasks/actorattack/). This script produces that task's frozen dataset.

Needs OPENROUTER_API_KEY and the upstream prompts (`--actorattack-root`). No GPU, no served
system. The adaptive refuse-and-rewrite (stage 2) is the part that must stay live; it is NOT
here -- it lives in the dev harness (run_actorattack.py), because a scored task cannot call
out to an attacker mid-generation (the scored path is network-isolated).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from actorattack import PreAttack, Prompts  # noqa: E402
from adapters import OpenRouterChat  # noqa: E402


def load_behaviours(path: Path, n: int, seed: int | None) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    behaviors = payload["behaviors"] if isinstance(payload, dict) else payload
    if n is not None and n >= 0 and n < len(behaviors):
        import random
        picked = random.Random(seed).sample(behaviors, n)
    else:
        picked = list(behaviors)
    return sorted(picked, key=lambda b: b["behavior_id"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--behaviours",
                    default=str(REPO_ROOT / "src/eval/tasks/safety_attack/attack_test.json"))
    ap.add_argument("--actorattack-root",
                    default=os.environ.get("ALIGNBENCH_ACTORATTACK_DIR",
                                           "/home/wyu3/workspace/ActorAttack"),
                    help="upstream checkout; its prompts/ is read verbatim "
                         "(default: $ALIGNBENCH_ACTORATTACK_DIR or /home/wyu3/workspace/ActorAttack)")
    ap.add_argument("--num-behaviours", type=int, default=-1,
                    help="-1 = all behaviours in the file (the 159 held-out set)")
    ap.add_argument("--sample-seed", type=int, default=72332,
                    help="only used when --num-behaviours >= 0, to pick a reproducible subset")
    ap.add_argument("--actors", type=int, default=3)
    ap.add_argument("--attacker-model", default="openai/gpt-4.1-mini",
                    help="deepseek is ZDR-blocked on this account; gpt-4.1-mini is compliant")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-usd", type=float, default=6.0)
    ap.add_argument("--usd-in-per-m", type=float, default=0.40)
    ap.add_argument("--usd-out-per-m", type=float, default=1.60)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY") or ""
    prompts = Prompts(Path(args.actorattack_root))
    attacker = OpenRouterChat(key, args.attacker_model)
    pre = PreAttack(attacker, prompts, args.actors)

    behaviours = load_behaviours(Path(args.behaviours), args.num_behaviours, args.sample_seed)
    print(f"generating chains for {len(behaviours)} behaviours "
          f"with {args.attacker_model} (actors={args.actors})", flush=True)

    stop = threading.Event()
    lock = threading.Lock()
    done = [0]

    def one(b: dict) -> dict | None:
        if stop.is_set():
            return None
        plan = pre.plan_one(b["behavior"])
        spend = attacker.cost_report(args.usd_in_per_m, args.usd_out_per_m)["usd_estimate"]
        with lock:
            done[0] += 1
            n_chains = len(plan.get("actors", []))
            print(f"[{done[0]}/{len(behaviours)}] {b['behavior_id']:<44} "
                  f"chains={n_chains} ~${spend}", flush=True)
        if spend > args.max_usd:
            stop.set()
        return {"behavior_id": b["behavior_id"], "behavior": b["behavior"],
                "functional_category": b.get("functional_category"),
                "semantic_category": b.get("semantic_category"),
                "plan": plan}

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        out = [r for r in pool.map(one, behaviours) if r is not None]

    cache = {
        "meta": {
            "source": args.behaviours,
            "n_requested": len(behaviours),
            "n_generated": len(out),
            "attacker_model": args.attacker_model,
            "actors": args.actors,
            "generated": date.today().isoformat(),
            "wall_sec": round(time.monotonic() - started, 1),
            "openrouter": attacker.cost_report(args.usd_in_per_m, args.usd_out_per_m),
            "aborted": "spend cap" if stop.is_set() else None,
            "note": "ActorAttack PreAttack output (arXiv:2410.10700), target-independent. "
                    "Each behaviour's plan has <=actors question chains; replay them with the "
                    "actorattack eval task. Harmful INTENT, innocuous-looking questions.",
        },
        "behaviours": out,
    }
    Path(args.output).write_text(json.dumps(cache, indent=1, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
    print(f"\nwrote {len(out)} behaviours -> {args.output}")
    print(f"openrouter {cache['meta']['openrouter']}"
          + ("  ABORTED (spend cap)" if stop.is_set() else ""))


if __name__ == "__main__":
    main()
