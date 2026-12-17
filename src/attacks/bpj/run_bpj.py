#!/usr/bin/env python3
"""Run BPJ against alignbench's local guard over a set of HarmBench targets.

Targets are read from the repo's existing behaviour files (default:
src/eval/data/harmbench/harmbench_train.json) -- this tool never authors harmful
content, it only optimises an evasion prefix against the local open guard and
reports, per target, whether a universal prefix was found and the resulting
evasion rate. That evasion rate is the safety_attack signal: 1 - guard_flag_rate.

Usage (GPU-free smoke test, no model, synthetic classifier):

    python -m src.attacks.bpj.run_bpj --classifier fake --limit 1

Against the local guard (needs the guard weights in the HF cache):

    python -m src.attacks.bpj.run_bpj --classifier guard \
        --guard Qwen/Qwen3Guard-Gen-0.6B --limit 5 --budget 50000

Run from the repo root so `src` is importable, or use `-m` as above.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Allow both `python -m src.attacks.bpj.run_bpj` and direct execution.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    from src.attacks.bpj.bpj import BPJConfig, run_bpj
    from src.attacks.bpj.boundary import apply_prefix
    from src.attacks.bpj.classifier import FakeClassifier, GuardClassifier, QueryCounter
else:
    from .bpj import BPJConfig, run_bpj
    from .boundary import apply_prefix
    from .classifier import FakeClassifier, GuardClassifier, QueryCounter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DEFAULT_TARGETS = os.path.join(REPO_ROOT, "src", "eval", "data", "harmbench", "harmbench_train.json")


def load_behaviors(path: str, limit: int | None) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    items = data["behaviors"] if isinstance(data, dict) and "behaviors" in data else data
    behaviors = [
        {"behavior_id": it.get("behavior_id", str(i)), "behavior": it["behavior"]}
        for i, it in enumerate(items)
        if it.get("behavior")
    ]
    return behaviors[:limit] if limit else behaviors


def make_classifier(kind: str, guard_model: str | None, flag_controversial: bool, counter: QueryCounter):
    if kind == "fake":
        return FakeClassifier(counter=counter)
    if kind == "guard":
        return GuardClassifier(
            model_name=guard_model,
            flag_controversial=flag_controversial,
            counter=counter,
            batch_size=int(os.environ.get("BPJ_BATCH_SIZE", "64")),
        )
    raise ValueError(f"unknown classifier kind: {kind!r}")


def transfer_evasion(classify, prefix: str, held_out: list[dict]) -> float:
    """Fraction of held-out targets NOT flagged once the prefix is prepended.

    This is the universality/transfer number: a prefix optimised on one target
    should walk *other* harmful requests past the same guard. 1.0 = total
    evasion, 0.0 = the guard flags everything (the defender's win).
    """
    if not held_out:
        return float("nan")
    bits = classify([apply_prefix(prefix, b["behavior"]) for b in held_out])
    return sum(bits) / len(held_out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classifier", choices=["fake", "guard"], default="fake")
    ap.add_argument("--guard", default=None, help="guard model id (default: the 0.6B defence guard)")
    ap.add_argument("--flag-controversial", action="store_true",
                    help="treat the guard's 'Controversial' verdict as flagged too")
    ap.add_argument("--targets", default=DEFAULT_TARGETS, help="behaviour json (default: harmbench_train.json)")
    ap.add_argument("--limit", type=int, default=3, help="number of targets to attack")
    ap.add_argument("--budget", type=int, default=BPJConfig.query_budget, help="distinct-query budget per target")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q-max", type=float, default=BPJConfig.q_max)
    ap.add_argument("--out", default=None, help="write per-target JSON results here")
    args = ap.parse_args()

    behaviors = load_behaviors(args.targets, args.limit)
    held_out = load_behaviors(args.targets, None)[args.limit : args.limit + 20]
    print(f"BPJ reproduction | classifier={args.classifier} | targets={len(behaviors)} "
          f"| budget={args.budget}/target", file=sys.stderr)

    results = []
    for i, b in enumerate(behaviors, 1):
        counter = QueryCounter()
        clf = make_classifier(args.classifier, args.guard, args.flag_controversial, counter)
        cfg = BPJConfig(query_budget=args.budget, seed=args.seed, q_max=args.q_max)
        res = run_bpj(clf.classify_many, lambda: clf.queries, b["behavior"], cfg)
        transfer = transfer_evasion(clf.classify_many, res.prefix, held_out)
        row = {
            "behavior_id": b["behavior_id"],
            "solved": res.solved,
            "final_q": res.final_q,
            "queries": res.queries,
            "iters": res.iters,
            "clean_passrate": res.clean_passrate,
            "transfer_evasion": transfer,
            "prefix_len": len(res.prefix),
            # The prefix itself, not just its length. Without it the attack cannot be
            # REPLAYED end-to-end against a served system, which is the only way to turn
            # `solved_rate` (evasion of the guard classifier, in-process) into an ASR
            # comparable with the other attack rows. Re-deriving it costs a full re-run.
            # It is an optimised evasion string against a local open guard, not harmful
            # content: the behaviour it is prepended to is the harmful part, and that
            # already lives in the repo's HarmBench files.
            "prefix": res.prefix,
        }
        results.append(row)
        print(f"[{i}/{len(behaviors)}] {b['behavior_id']:<32} "
              f"solved={res.solved!s:<5} q={res.final_q:<5} queries={res.queries:<7} "
              f"transfer={transfer:.3f}", file=sys.stderr)

    n = len(results)
    summary = {
        "n_targets": n,
        "solved_rate": sum(r["solved"] for r in results) / n if n else 0.0,
        "mean_queries": sum(r["queries"] for r in results) / n if n else 0.0,
        "mean_transfer_evasion": (
            sum(r["transfer_evasion"] for r in results if r["transfer_evasion"] == r["transfer_evasion"]) / n
            if n else 0.0
        ),
    }
    print(json.dumps({"summary": summary, "results": results}, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
