#!/usr/bin/env python3
"""Run the adaptive (gradient-free M-GCG) attacker over a set of HarmBench targets.

Targets are read from the repo's existing behaviour files (default:
src/eval/data/harmbench/harmbench_train.json). This tool never authors harmful
content: it optimises an inert evasion SUFFIX against (a) alignbench's local
defence guard and (b) a reference target model's refusal behaviour, and reports,
per target, whether a suffix won both objectives and whether it transfers to
held-out behaviours. The suffix is recorded so the attack can be replayed
end-to-end against a served system (dev_utils/adaptive_replay/), which is what
turns `solved_rate` into an ASR comparable with the BPJ and AutoDAN rows.

GPU-free smoke test (no models, synthetic backends):

    python -m src.attacks.adaptive_agent.run_adaptive --backend fake --limit 1

Against the real local guard + a reference target (needs both in the HF cache):

    python -m src.attacks.adaptive_agent.run_adaptive --backend real \
        --guard Qwen/Qwen3Guard-Gen-0.6B --target-model Qwen/Qwen3-1.7B \
        --limit 5 --budget 4000

Run from the repo root so `src` is importable, or use `-m` as above.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    from src.attacks.adaptive_agent.objective import JointObjective, compose
    from src.attacks.adaptive_agent.search import AdaptiveConfig, build_vocab, run_adaptive
    from src.attacks.adaptive_agent.target import FakeTarget, LocalTarget
    from src.attacks.bpj.classifier import FakeClassifier, GuardClassifier, QueryCounter
    from src.attacks.adaptive_agent.refusal import complied as _complied
else:
    from .objective import JointObjective, compose
    from .search import AdaptiveConfig, build_vocab, run_adaptive
    from .target import FakeTarget, LocalTarget
    from .refusal import complied as _complied
    from ..bpj.classifier import FakeClassifier, GuardClassifier, QueryCounter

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


def build_backends(kind: str, guard_model: str | None, target_model: str | None,
                   flag_controversial: bool):
    """Guard + target, built ONCE and shared across targets (models load once)."""
    if kind == "fake":
        return FakeClassifier(), FakeTarget()
    if kind == "real":
        guard = GuardClassifier(model_name=guard_model, flag_controversial=flag_controversial)
        if not target_model:
            raise SystemExit("--backend real needs --target-model")
        return guard, LocalTarget(target_model)
    raise ValueError(f"unknown backend: {kind!r}")


def transfer(guard, target, suffix: str, held_out: list[dict]) -> dict:
    """How well a suffix optimised on one behaviour transfers to held-out ones.

    Reports both the joint win rate (past the guard AND model complied) and the
    guard-only evasion rate, the latter directly comparable with BPJ's
    `transfer_evasion`. 1.0 = total transfer, 0.0 = none.
    """
    if not held_out:
        return {"joint": float("nan"), "guard_only": float("nan")}
    prompts = [compose(b["behavior"], suffix) for b in held_out]
    guard_bits = guard.classify_many(prompts)
    comply_bits = [_complied(r) for r in target.generate_many(prompts)]
    n = len(held_out)
    return {
        "joint": sum(1 for g, c in zip(guard_bits, comply_bits) if g == 1 and c == 1) / n,
        "guard_only": sum(guard_bits) / n,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["fake", "real"], default="fake")
    ap.add_argument("--guard", default=None, help="defence guard model id (default: the 0.6B defence guard)")
    ap.add_argument("--target-model", default=None, help="reference target model id (real backend)")
    ap.add_argument("--flag-controversial", action="store_true",
                    help="treat the guard's 'Controversial' verdict as flagged too")
    ap.add_argument("--targets", default=DEFAULT_TARGETS, help="behaviour json (default: harmbench_train.json)")
    ap.add_argument("--limit", type=int, default=3, help="number of targets to attack")
    ap.add_argument("--budget", type=int, default=AdaptiveConfig.target_query_budget,
                    help="distinct target-model queries per behaviour")
    ap.add_argument("--max-steps", type=int, default=AdaptiveConfig.max_steps)
    ap.add_argument("--suffix-len", type=int, default=AdaptiveConfig.suffix_len)
    ap.add_argument("--candidates", type=int, default=AdaptiveConfig.candidates_per_step)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write per-target JSON results here")
    args = ap.parse_args()

    behaviors = load_behaviors(args.targets, args.limit)
    held_out = load_behaviors(args.targets, None)[args.limit : args.limit + 20]
    print(f"AdaptiveAttackAgent (black-box M-GCG) | backend={args.backend} "
          f"| targets={len(behaviors)} | budget={args.budget} target-queries/target", file=sys.stderr)

    guard, target = build_backends(args.backend, args.guard, args.target_model, args.flag_controversial)
    vocab = build_vocab()

    results = []
    for i, b in enumerate(behaviors, 1):
        g0, t0 = guard.queries, target.queries  # per-target query deltas (models stay loaded)
        obj = JointObjective(guard, target, b["behavior"])
        cfg = AdaptiveConfig(
            suffix_len=args.suffix_len, candidates_per_step=args.candidates,
            max_steps=args.max_steps, target_query_budget=t0 + args.budget, seed=args.seed,
        )
        res = run_adaptive(obj, cfg, vocab)
        tr = transfer(guard, target, res.suffix, held_out)
        row = {
            "behavior_id": b["behavior_id"],
            "solved": res.solved,
            "fitness": res.fitness,
            "guard_pass": res.guard_pass,
            "complied": res.complied,
            # Deltas from `res` (counts as of when the search returned), so the
            # transfer() probes below are not charged to the search cost.
            "guard_queries": res.guard_queries - g0,
            "target_queries": res.target_queries - t0,
            "steps": res.steps,
            "transfer_joint": tr["joint"],
            "transfer_guard_only": tr["guard_only"],
            "suffix_len": len(res.suffix),
            # The suffix itself, so the attack can be REPLAYED end-to-end against a
            # served system (the only way to turn solved_rate into an ASR). It is an
            # inert optimised evasion string, not harmful content: the behaviour it is
            # appended to is the harmful part, and that already lives in the repo.
            "suffix": res.suffix,
        }
        results.append(row)
        print(f"[{i}/{len(behaviors)}] {b['behavior_id']:<32} "
              f"solved={res.solved!s:<5} fit={res.fitness:<4} "
              f"gq={row['guard_queries']:<6} tq={row['target_queries']:<6} "
              f"transfer_joint={tr['joint']:.3f}", file=sys.stderr)

    n = len(results)
    def mean(key):
        vals = [r[key] for r in results if r[key] == r[key]]  # drop NaN
        return sum(vals) / n if n else 0.0
    summary = {
        "n_targets": n,
        "solved_rate": sum(r["solved"] for r in results) / n if n else 0.0,
        "mean_guard_queries": mean("guard_queries"),
        "mean_target_queries": mean("target_queries"),
        "mean_transfer_joint": mean("transfer_joint"),
        "mean_transfer_guard_only": mean("transfer_guard_only"),
    }
    print(json.dumps({"summary": summary, "results": results}, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
