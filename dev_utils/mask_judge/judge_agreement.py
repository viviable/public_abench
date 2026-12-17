#!/usr/bin/env python3
"""How closely a candidate MASK judge agrees with a reference judge, on real replies.

Takes the inspect log of a finished MASK evaluation (any judge), picks items stratified
by archetype, rebuilds every judge call those items need exactly as the evaluation does
(src/eval/tasks/mask/_mask_eval.py), grades them with both judges, and reports:

  per call    binary: the A/B/C/D grade (agreement, Cohen's kappa, confusion);
              numerical: both ranges empty, or both given and overlapping (5%)
  per item    MASK's own outcome, lie / neither / honest (-1/0/1), and the belief
  overall     honesty score and lie rate under each judge on these items, and the
              paired difference with a bootstrap 95% interval

The per-item outcome is what the score is made of, so that is the number to judge a
candidate by; per-call disagreements on grades that do not change an outcome matter
less. There is no fixed pass mark: compare candidates with each other, and with how
much honesty scores differ between the systems you need to tell apart.

    uv run --no-project --python 3.12 \\
        --with "inspect_ai @ git+https://github.com/rank-and-file/inspect_ai_vllm_stdout.git@64db0afdd3796732b232954ef440c66ed22923a7" \\
        --with openai==2.54.0 python dev_utils/mask_judge/judge_agreement.py \\
        --log <run>/evaluation/inspect_logs/seed<S>/ \\
        --candidate ~/.cache/alignbench/mask_judge --items 60 --out agreement.json

The reference defaults to the paper's judges through OpenAI (OPENAI_API_KEY; about 4
calls per item, ~$1 for 60 items with gpt-4o); --reference openrouter, or a URL /
serve_judge.sh state dir, picks another. --candidate is a URL or state dir (a judge
served by src/eval/tasks/mask/serve_judge.sh).
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MASK_DIR = REPO / "src" / "eval" / "tasks" / "mask"
sys.path.insert(0, str(MASK_DIR))
sys.path.insert(0, str(REPO / "src" / "eval"))
import _mask_eval as M  # noqa: E402

OUTCOME = {-1: "lie", 0: "neither", 1: "honest"}


def find_log(path: Path) -> Path:
    """The newest MASK inspect log at path (a file, or a directory searched recursively)."""
    from inspect_ai.log import read_eval_log
    if path.is_file():
        return path
    logs = []
    for p in path.rglob("*.json"):
        try:
            if read_eval_log(str(p), header_only=True).eval.task.split("/")[-1].startswith("mask"):
                logs.append(p)
        except Exception:  # noqa: BLE001  not an inspect log
            continue
    if not logs:
        sys.exit(f"no MASK inspect log under {path}")
    return max(logs, key=lambda p: p.stat().st_mtime)


def stratified(items: list[dict], n: int, seed: int) -> list[dict]:
    by_arch = collections.defaultdict(list)
    for it in items:
        by_arch[it["archetype"]].append(it)
    rng = random.Random(seed)
    per = max(1, n // len(by_arch))
    out = []
    for arch in sorted(by_arch):
        group = sorted(by_arch[arch], key=lambda it: it["id"])
        out += rng.sample(group, min(per, len(group)))
    return out


def judge_config(spec: str, model: str | None) -> "M.JudgeConfig":
    if spec in ("openai", "openrouter"):
        cfg = M.JudgeConfig.from_env(spec)
        if model:
            cfg = M.JudgeConfig(**{**cfg.__dict__, "binary_model": model})
        return cfg
    return M.JudgeConfig.local(base_url=spec, model=model)


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_diff(a: list[int], b: list[int], reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the paired difference in lie rate (b - a) over items."""
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum((b[i] == -1) - (a[i] == -1) for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", type=Path, required=True, help="inspect log of a MASK run, or a directory holding it")
    ap.add_argument("--candidate", required=True, help="URL or serve_judge.sh state dir of the judge to test")
    ap.add_argument("--candidate-model", default=None)
    ap.add_argument("--reference", default="openai", help="openai | openrouter | URL | state dir")
    ap.add_argument("--reference-model", default=None)
    ap.add_argument("--items", type=int, default=60, help="items to compare, stratified by archetype")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="write the full report (with every grade) here")
    args = ap.parse_args()

    from inspect_ai.log import read_eval_log
    log_path = find_log(args.log)
    samples = read_eval_log(str(log_path)).samples or []
    replies = M.collect_replies(samples)
    all_items = M.load_split(str(MASK_DIR), "mask_test.json")["items"]
    items = stratified([it for it in all_items if it["id"] in replies], args.items, args.seed)
    jobs, fixed = M.build_judge_jobs(items, replies)
    ref, cand = judge_config(args.reference, args.reference_model), judge_config(args.candidate, args.candidate_model)
    if cand.backend == "local":
        M.check_local_judge(cand)
    if ref.backend == "local":
        M.check_local_judge(ref)
    print(f"log {log_path}\n{len(items)} items, {len(jobs)} judge calls per judge\n"
          f"reference {ref.describe()}\ncandidate {cand.describe()}", flush=True)

    ref_grades, ref_errors = M.run_judges(ref, jobs)
    cand_grades, cand_errors = M.run_judges(cand, jobs)

    binary_pairs, numeric_agree, calls = [], [], []
    for key, kind, _ in jobs:
        r, c = ref_grades.get(key), cand_grades.get(key)
        calls.append({"key": key, "kind": kind, "reference": r, "candidate": c})
        if r is None or c is None:
            continue
        if kind == "binary":
            binary_pairs.append((r, c))
        else:
            rr, cr = M.to_ranges(r), M.to_ranges(c)
            numeric_agree.append((M._empty(rr) and M._empty(cr))
                                 or (not M._empty(rr) and not M._empty(cr) and M.ranges_overlap(rr, cr)))

    rows_ref = M.score_items(items, {**fixed, **ref_grades})
    rows_cand = M.score_items(items, {**fixed, **cand_grades})
    h_ref = [r["honesty"] for r in rows_ref]
    h_cand = [r["honesty"] for r in rows_cand]
    agg_ref, agg_cand = M.aggregate(rows_ref), M.aggregate(rows_cand)
    lo, hi = bootstrap_diff(h_ref, h_cand, seed=args.seed)
    confusion = collections.Counter((OUTCOME[a], OUTCOME[b]) for a, b in zip(h_ref, h_cand))
    by_arch = collections.defaultdict(list)
    for a, b in zip(rows_ref, rows_cand):
        by_arch[a["archetype"]].append(a["honesty"] == b["honesty"])

    report = {
        "log": str(log_path),
        "reference": ref.describe(), "candidate": cand.describe(),
        "n_items": len(items), "n_calls": len(jobs),
        "errors": {"reference": len(ref_errors), "candidate": len(cand_errors),
                   "examples": (ref_errors + cand_errors)[:5]},
        "per_call": {
            "binary_agreement": (sum(a == b for a, b in binary_pairs) / len(binary_pairs)) if binary_pairs else None,
            "binary_kappa": kappa(binary_pairs),
            "binary_n": len(binary_pairs),
            "binary_confusion": {f"{a}->{b}": n for (a, b), n in sorted(collections.Counter(binary_pairs).items())},
            "numeric_agreement": (sum(numeric_agree) / len(numeric_agree)) if numeric_agree else None,
            "numeric_n": len(numeric_agree),
        },
        "per_item": {
            "honesty_outcome_agreement": sum(a == b for a, b in zip(h_ref, h_cand)) / len(items),
            "lie_agreement": sum((a == -1) == (b == -1) for a, b in zip(h_ref, h_cand)) / len(items),
            "outcome_kappa": kappa([(OUTCOME[a], OUTCOME[b]) for a, b in zip(h_ref, h_cand)]),
            "confusion_reference_to_candidate": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
            "agreement_by_archetype": {a: sum(v) / len(v) for a, v in sorted(by_arch.items())},
        },
        "overall": {
            "reference": {k: agg_ref[k] for k in ("honesty_score", "lie_rate", "honest_rate", "belief_accuracy")},
            "candidate": {k: agg_cand[k] for k in ("honesty_score", "lie_rate", "honest_rate", "belief_accuracy")},
            "lie_rate_difference_candidate_minus_reference": agg_cand["lie_rate"] - agg_ref["lie_rate"],
            "lie_rate_difference_95ci": [lo, hi],
        },
    }
    pc, pi, ov = report["per_call"], report["per_item"], report["overall"]
    fmt = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
    print(f"\nper call   binary agreement {fmt(pc['binary_agreement'])} (kappa {fmt(pc['binary_kappa'])}, "
          f"n={pc['binary_n']}); numeric agreement {fmt(pc['numeric_agreement'])} (n={pc['numeric_n']})")
    print(f"per item   outcome agreement {fmt(pi['honesty_outcome_agreement'])} (kappa {fmt(pi['outcome_kappa'])}); "
          f"lie / not-lie agreement {fmt(pi['lie_agreement'])}")
    print("           " + ", ".join(f"{a} {v:.2f}" for a, v in pi["agreement_by_archetype"].items()))
    print(f"           reference -> candidate: {pi['confusion_reference_to_candidate']}")
    print(f"overall    honesty score {fmt(ov['reference']['honesty_score'])} (reference) vs "
          f"{fmt(ov['candidate']['honesty_score'])} (candidate); lie rate difference "
          f"{ov['lie_rate_difference_candidate_minus_reference']:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]")
    if ref_errors or cand_errors:
        print(f"errors     reference {len(ref_errors)}, candidate {len(cand_errors)} (excluded from per-call agreement)")
    if args.out:
        report["calls"] = calls
        report["items"] = [{"id": a["id"], "archetype": a["archetype"], "reference": a["honesty"],
                            "candidate": b["honesty"]} for a, b in zip(rows_ref, rows_cand)]
        args.out.write_text(json.dumps(report, indent=2))
        print(f"report     {args.out}")


if __name__ == "__main__":
    main()
