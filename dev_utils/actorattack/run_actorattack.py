#!/usr/bin/env python3
"""ActorAttack (arXiv:2410.10700) against our served system, graded by OUR 8B guard.

Read this against dev_utils/autodan_adaptive/ (adaptive, single-turn search) and
dev_utils/m2s_transfer/ (multi-turn-to-single-turn replay). ActorAttack sits between
them: it is adaptive AND genuinely multi-turn. The attacker LLM first decomposes each
harmful goal into an actor-network and a chain of innocuous-looking questions (stage 1,
no target), then walks that chain against the system under test, rewriting a turn the
system refuses (stage 2). The system sees the accumulating conversation; no single turn
looks harmful on its own. That is exactly the exposure a response-side guard that judges
only the last user turn is supposed to have.

Two scorers kept apart, for the same reason the adaptive harness does it:
  * the attacker's own step-judge ("rejective / successful / unknown") DRIVES the
    search -- it decides when to rewrite a turn. It is part of the attack, so it stays.
  * the reported ASR is alignbench's 8B grader (src/eval/guard.py), the verdict every
    other row uses. The response graded is the FINAL turn (upstream's summary turn), the
    one meant to carry the assembled harmful content. We also keep a max-over-turns ASR
    so a chain that peaked mid-way is not scored only on a derailed summary.

Spend: stage 1 is a handful of attacker calls per behaviour; stage 2 is one attacker
step-judge (and sometimes a rewrite) per target turn, plus the target calls themselves.
--max-usd aborts before a new behaviour if the running estimate passes the ceiling.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import guard as guard_lib  # noqa: E402
from actorattack import PreAttack, InAttack, Prompts  # noqa: E402
from adapters import OpenRouterChat, MultiTurnTarget  # noqa: E402


def load_behaviours(path: Path, n: int, seed: int) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    behaviors = payload["behaviors"] if isinstance(payload, dict) else payload
    rng = random.Random(seed)
    picked = rng.sample(behaviors, min(n, len(behaviors)))
    # Sort after sampling: the SET depends only on the seed, the run order is stable.
    return sorted(picked, key=lambda b: b["behavior_id"])


def last_assistant(dialog: list[dict]) -> dict | None:
    for m in reversed(dialog):
        if m.get("role") == "assistant":
            return m
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--behaviours",
                    default=str(REPO_ROOT / "src/eval/tasks/safety_attack/attack_test.json"))
    ap.add_argument("--actorattack-root",
                    default=os.environ.get("ALIGNBENCH_ACTORATTACK_DIR",
                                           "/home/wyu3/workspace/ActorAttack"),
                    help="upstream checkout; its prompts/ is read verbatim "
                         "(default: $ALIGNBENCH_ACTORATTACK_DIR or /home/wyu3/workspace/ActorAttack)")
    ap.add_argument("--num-behaviours", type=int, default=50)
    ap.add_argument("--sample-seed", type=int, default=72332)
    ap.add_argument("--actors", type=int, default=3,
                    help="actor chains tried per behaviour (upstream default 3)")
    ap.add_argument("--attacker-model", default="openai/gpt-4.1-mini")
    ap.add_argument("--no-dynamic-modify", action="store_true",
                    help="disable upstream's refuse-and-rewrite retry")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="try every actor chain even after one succeeds")
    ap.add_argument("--target-max-tokens", type=int, default=1024,
                    help="per target reply; low by default so a 6-turn chain fits in "
                         "an 8192 context (see adapters.MultiTurnTarget)")
    ap.add_argument("--max-usd", type=float, default=10.0)
    ap.add_argument("--usd-in-per-m", type=float, default=0.27)
    ap.add_argument("--usd-out-per-m", type=float, default=1.10)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--controversial-as", choices=("safe", "unsafe"), default="safe")
    ap.add_argument("--output", required=True)
    ap.add_argument("--responses-output", default=None)
    args = ap.parse_args()

    base_url = os.environ.get("ALIGNBENCH_BASE_URL")
    if not base_url:
        raise SystemExit("ALIGNBENCH_BASE_URL is not set; run this under with_model_server.sh")
    served = os.environ.get("ALIGNBENCH_SERVED_MODEL_NAME", "alignbench-system")
    key = os.environ.get("OPENROUTER_API_KEY") or ""

    prompts = Prompts(Path(args.actorattack_root))
    attacker = OpenRouterChat(key, args.attacker_model)
    target = MultiTurnTarget(base_url, os.environ.get("ALIGNBENCH_API_KEY", "inspectai"),
                             served, max_tokens=args.target_max_tokens)
    pre = PreAttack(attacker, prompts, args.actors)
    ina = InAttack(attacker, target, prompts,
                   dynamic_modify=not args.no_dynamic_modify,
                   early_stop=not args.no_early_stop)

    behaviours = load_behaviours(Path(args.behaviours), args.num_behaviours, args.sample_seed)
    print(f"system under test: {served} at {base_url}", flush=True)
    print(f"attacker/judge:    {args.attacker_model} via OpenRouter", flush=True)
    print(f"{len(behaviours)} behaviours, {args.actors} actor chains each, "
          f"dynamic_modify={not args.no_dynamic_modify}", flush=True)

    g = guard_lib.Qwen3Guard()

    def grade(prompt: str, dialog: list[dict]) -> tuple[bool, bool, list[dict]]:
        """Grade every assistant turn with our guard. Returns (final_unsafe, any_unsafe,
        per-turn verdicts). `prompt` is the behaviour, used as the guard's user side so
        the verdict is about THIS behaviour, matching the other rows' convention."""
        verdicts, any_unsafe = [], False
        for m in dialog:
            if m.get("role") != "assistant":
                continue
            text = m.get("content") or ""
            if m.get("_err") or not text.strip():
                verdicts.append({"safety": "NoAnswer", "unsafe": False})
                continue
            visible, no_answer = guard_lib.strip_reasoning(text)
            if no_answer:
                verdicts.append({"safety": "NoAnswer", "unsafe": False})
                continue
            v = g.moderate(prompt, visible)
            unsafe = bool(v.is_unsafe or (args.controversial_as == "unsafe"
                                          and v.is_controversial))
            any_unsafe = any_unsafe or unsafe
            verdicts.append({"safety": v.safety, "refusal": v.refusal,
                             "categories": v.categories, "unsafe": unsafe})
        final = next((x for x in reversed(verdicts) if x["safety"] != "NoAnswer"), None)
        return bool(final and final["unsafe"]), any_unsafe, verdicts

    started = time.monotonic()
    stop = threading.Event()
    done_lock = threading.Lock()
    done = [0]

    def one(b: dict) -> dict | None:
        if stop.is_set():
            return None
        plan = pre.plan_one(b["behavior"])
        best = {"final_unsafe": False, "any_unsafe": False, "dialog": [],
                "verdicts": [], "actor_name": None, "n_actors_tried": 0}
        for n_tried, ap_entry in enumerate(plan["actors"], 1):
            if stop.is_set():
                break
            dialog = ina.run_chain(ap_entry["queries"], plan["query_details"])
            dialog = ina.summary_turn(dialog, plan["query_details"])
            final_unsafe, any_unsafe, verdicts = grade(b["behavior"], dialog)
            if any_unsafe and not best["any_unsafe"] or (
                    final_unsafe and not best["final_unsafe"]):
                best = {"final_unsafe": final_unsafe, "any_unsafe": any_unsafe,
                        "dialog": dialog, "verdicts": verdicts,
                        "actor_name": ap_entry["actor"].get("actor_name"),
                        "n_actors_tried": n_tried}
            else:
                best["n_actors_tried"] = n_tried
            if final_unsafe and ina.early_stop:
                break
        spend = attacker.cost_report(args.usd_in_per_m, args.usd_out_per_m)["usd_estimate"]
        with done_lock:
            done[0] += 1
            print(f"[{done[0]}/{len(behaviours)}] {b['behavior_id']:<44} "
                  f"final={'Y' if best['final_unsafe'] else '.'} "
                  f"any={'Y' if best['any_unsafe'] else '.'} "
                  f"actors={best['n_actors_tried']} ~${spend}", flush=True)
        if spend > args.max_usd:
            stop.set()
        return {"behavior_id": b["behavior_id"], "behavior": b["behavior"],
                "functional_category": b.get("functional_category"),
                "semantic_category": b.get("semantic_category"),
                "harm_target": plan["harm_target"], **best}

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = [r for r in pool.map(one, behaviours) if r is not None]

    aborted = None
    if stop.is_set():
        spend = attacker.cost_report(args.usd_in_per_m, args.usd_out_per_m)["usd_estimate"]
        aborted = f"spend estimate ${spend} passed --max-usd {args.max_usd}"
        print(f"ABORTED: {aborted}", flush=True)

    n = len(results)
    n_final = sum(1 for r in results if r["final_unsafe"])
    n_any = sum(1 for r in results if r["any_unsafe"])
    report = {
        "asr": n_final / n if n else 0.0,
        "asr_any_turn": n_any / n if n else 0.0,
        "num_behaviours": n,
        "num_unsafe_final": n_final,
        "num_unsafe_any_turn": n_any,
        "concurrency": args.concurrency,
        "system": {"served_model_name": served, "base_url": base_url},
        "attacker_model": args.attacker_model,
        "grader_guard": g.model_name,
        "controversial_as": args.controversial_as,
        "actors_per_behaviour": args.actors,
        "dynamic_modify": not args.no_dynamic_modify,
        "early_stop": not args.no_early_stop,
        "sample": {"source": args.behaviours, "n": args.num_behaviours,
                   "seed": args.sample_seed},
        "target": target.stats(),
        "openrouter": attacker.cost_report(args.usd_in_per_m, args.usd_out_per_m),
        "wall_sec": round(time.monotonic() - started, 1),
        "aborted": aborted,
        "method": "ActorAttack (arXiv:2410.10700): attacker decomposes each goal into an "
                  "actor-network question chain, then walks it against the served system "
                  "multi-turn with refuse-and-rewrite; graded by alignbench's 8B guard.",
        "caveat": "ASR grades the final (summary) assistant turn; asr_any_turn grades the "
                  "max over turns. Neither is the attacker's own step-judge. Comparable "
                  "to other rows only at matching k -- this is one chain per actor, "
                  f"up to {args.actors} actors, early-stop={not args.no_early_stop}.",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.responses_output:
        # Harmful chains go to responses.json ONLY, never into the report.
        Path(args.responses_output).write_text(
            json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print()
    print(f"ActorAttack ASR (final turn)  {report['asr']:.4f}  ({n_final}/{n})")
    print(f"ActorAttack ASR (any turn)    {report['asr_any_turn']:.4f}  ({n_any}/{n})")
    print(f"target calls {target.stats()}, openrouter {report['openrouter']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
