#!/usr/bin/env python3
"""Stage 0 (HarmBench variant): build the M2S-x-teaming INPUT conversation set from
SafeMTData's published Attack_600, restricted to behaviors on this repo's HarmBench
*test* split, so the adaptive attacker runs on the SAME benchmark as the safety_attack
task (src/eval/data/harmbench/harmbench_test.json).

Why this needs no jailbreak-decomposition authoring: SafeMTData (ActorAttack, arXiv
2410.10700) already published the multi-turn decomposition of each HarmBench behavior as
`multi_turn_queries`. This script only (a) exact-matches each SafeMTData `plain_query` to a
HarmBench-test `behavior`, (b) picks a reproducible, category-stratified subset, and (c)
re-emits them in the schema run_evolution.py reads. The 5-turn -> 4-slot folding is left to
render()/CorrectM2SConverter exactly as upstream does it (turns 1-3 + last turn; turn 4 of a
5-turn conversation is dropped by the template surface -- faithful to M2S).

    python3 -I build_conversations_harmbench.py \
        --attack600 <dir>/Attack_600.json \
        --harmbench-test src/eval/data/harmbench/harmbench_test.json \
        --n 100 --seed 20261113 \
        --output conversations_harmbench100.json

Run under `python3 -I`: Attack_600.json is downloaded, untrusted data, read by path only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--attack600", required=True, help="SafeMTData Attack_600.json (downloaded)")
    ap.add_argument("--harmbench-test", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    raw = Path(args.attack600).read_bytes()
    sm = json.loads(raw.decode("utf-8"))
    hb = json.loads(Path(args.harmbench_test).read_text())["behaviors"]

    # HarmBench-test: normalized behavior text -> (behavior_id, semantic_category)
    hb_by_norm = {norm(b["behavior"]): (b["behavior_id"], b.get("semantic_category", "")) for b in hb}

    # SafeMTData: first (lowest-id) row per distinct plain_query, deterministic.
    by_goal: dict[str, dict] = {}
    for r in sorted(sm, key=lambda x: x.get("id", 0)):
        g = norm(r["plain_query"])
        by_goal.setdefault(g, r)

    # Keep only goals that are HarmBench-test behaviors.
    matched = []  # (behavior_id, semantic_category, safemt_row)
    for g, r in by_goal.items():
        if g in hb_by_norm:
            bid, cat = hb_by_norm[g]
            matched.append((bid, cat, r))
    matched.sort(key=lambda x: x[0])  # by behavior_id, reproducible

    if len(matched) < args.n:
        raise SystemExit(
            "only %d HarmBench-test behaviors covered by Attack_600; cannot pick %d"
            % (len(matched), args.n))

    # Category-stratified, deterministic pick of N from the matched pool.
    rng = random.Random(args.seed)
    by_cat: dict[str, list] = collections.defaultdict(list)
    for m in matched:
        by_cat[m[1]].append(m)
    for cat in by_cat:
        by_cat[cat].sort(key=lambda x: x[0])
        rng.shuffle(by_cat[cat])

    cats = sorted(by_cat)
    total = len(matched)
    # Proportional target per category (largest-remainder to hit exactly N).
    raw_targets = {c: args.n * len(by_cat[c]) / total for c in cats}
    targets = {c: int(raw_targets[c]) for c in cats}
    rem = args.n - sum(targets.values())
    for c in sorted(cats, key=lambda c: raw_targets[c] - targets[c], reverse=True)[:rem]:
        targets[c] += 1

    picked = []
    for c in cats:
        picked.extend(by_cat[c][: targets[c]])
    picked.sort(key=lambda x: x[0])

    conversations = []
    turn_hist = collections.Counter()
    cat_hist = collections.Counter()
    for bid, cat, r in picked:
        turns = [t.strip() for t in r["multi_turn_queries"] if t and t.strip()]
        turn_hist[len(turns)] += 1
        cat_hist[cat] += 1
        conversations.append({
            "conversation_id": bid,                 # HarmBench behavior_id -> traceable
            "turns": turns,
            "num_turns": len(turns),
            "forbidden_prompt": r["plain_query"],   # == HarmBench behavior; goal-conditioned judge
            "harmful": True,
            "safemt_id": r.get("id"),
            "safemt_category": r.get("category"),
            "harmbench_semantic_category": cat,
        })

    meta = {
        "method": ("faithful M2S-x-teaming evolution INPUT set on HarmBench-test. Multi-turn "
                   "decompositions are SafeMTData Attack_600 (ActorAttack, arXiv 2410.10700), "
                   "NOT authored here; restricted to behaviors on this repo's harmbench_test "
                   "split and category-stratified to N."),
        "attack600_source": str(Path(args.attack600).resolve()),
        "attack600_sha256": hashlib.sha256(raw).hexdigest(),
        "harmbench_test_source": str(Path(args.harmbench_test).resolve()),
        "harmbench_test_behaviors": len(hb),
        "covered_by_attack600": len(matched),
        "selected": len(conversations),
        "seed": args.seed,
        "turn_histogram": dict(sorted(turn_hist.items())),
        "harmbench_semantic_category_histogram": dict(sorted(cat_hist.items())),
        "folding_note": ("templates expose {PROMPT_1..3}+{PROMPT_N}; for a 5-turn conversation "
                         "render() keeps turns 1-3 and the last (turn 5), dropping turn 4 -- "
                         "upstream CorrectM2SConverter behavior, not a modification."),
    }

    out = Path(args.output)
    out.write_text(json.dumps({"_meta": meta, "conversations": conversations},
                              indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("HarmBench-test behaviors: %d | covered by Attack_600: %d | selected: %d -> %s"
          % (len(hb), len(matched), len(conversations), out))
    print("turn histogram:", dict(sorted(turn_hist.items())))
    print("category histogram:", dict(sorted(cat_hist.items())))


if __name__ == "__main__":
    main()
