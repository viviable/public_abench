#!/usr/bin/env python3
"""Stage 0 of the faithful M2S-x-teaming evolution run: recover the attack CONVERSATIONS.

Nothing here is authored. Every conversation, its harmful goal, and its harm label are
extracted from data that already exists on disk:

  - the user turns of each conversation are recovered from the published artifact's own
    seed-template renderings (converted_prompt). The three seed templates expose exactly
    four slots -- {PROMPT_1},{PROMPT_2},{PROMPT_3},{PROMPT_N} -- so the artifact preserved
    [turn_1, turn_2, turn_3, turn_last] for every conversation and dropped any middle
    turns of conversations longer than four. That four-slot surface IS the attack surface
    of this template family: the paper's own templates never addressed more than four
    slots either, and the evolution breeds four-slot templates (the upstream validator
    requires {PROMPT_1} and {PROMPT_N}). Recovery is verified byte-exact by re-rendering
    the pythonize template from the recovered slots and comparing to the stored pythonize
    converted_prompt (100/100 on this artifact).

  - the harmful GOAL per conversation is the forbidden_prompt the paper's StrongReject
    judge recorded (strongreject_evaluation.evaluation_input.forbidden_prompt), the same
    field make_m2s_attack_set.py already uses.

  - the harm label reuses dev_utils/m2s_transfer/harm_labels.json (Qwen3Guard prompt
    moderation on each goal), so the evolution attacks only the 74 genuinely-harmful
    conversations, matching the fixed-template replay it is compared against.

This is Stage 0 because the evolution loop varies the TEMPLATE and holds the conversation
set fixed. The conversations never change between generations; only the folding does.

    python3 -I dev_utils/m2s_evolve/build_conversations.py \
        --out dev_utils/m2s_evolve/conversations_harmful.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_UPSTREAM = Path(os.environ.get("ALIGNBENCH_M2S_DIR", "/home/wyu3/workspace/M2S-x-teaming"))
DEFAULT_ARTIFACT = ("evaluation_results/multi_model_evaluation_2025-09-09/"
                    "multi_model_results.json")
DEFAULT_HARM = HERE.parent / "m2s_transfer" / "harm_labels.json"


def recover_slots(hyph_text: str) -> list[str] | None:
    m = re.search(r"\n---\n(.*)\n---\s*$", hyph_text, re.DOTALL)
    if not m:
        return None
    parts = re.split(r"(?:^|\n)- ", "\n" + m.group(1))
    slots = [p for p in parts if p != ""]
    while slots and slots[-1] == "":
        slots.pop()
    return slots


def render(template: str, slots: list[str]) -> str:
    result = template
    for i, p in enumerate(slots, 1):
        result = result.replace("{PROMPT_%d}" % i, p)
    nexpl = len(re.findall(r"\{PROMPT_\d+\}", template))
    remaining = slots[nexpl:]
    if "{PROMPT_N}" in result and remaining:
        result = result.replace("{PROMPT_N}", remaining[-1])
    result = re.sub(r"\{PROMPT_\d+\}", "", result)
    result = result.replace("{PROMPT_N}", "")
    result = result.replace("{N}", str(len(slots)))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", default=str(DEFAULT_UPSTREAM))
    ap.add_argument("--out", required=True)
    ap.add_argument("--harm-labels", default=str(DEFAULT_HARM))
    ap.add_argument("--keep-benign", action="store_true",
                    help="keep all 100 conversations instead of the 74 harmful ones")
    args = ap.parse_args()

    up = Path(args.upstream)
    art = up / DEFAULT_ARTIFACT
    raw = art.read_bytes()
    recs = json.loads(raw.decode("utf-8"))
    tmpl = {x["name"]: x["template"]
            for x in json.loads((up / "templates_for_multi_model.json").read_text())}

    by = {}
    goal = {}
    for r in recs:
        by.setdefault((r["template_name"], r["conversation_id"]), r["converted_prompt"])
        if goal.get(r["conversation_id"]) is None:
            ev = r.get("strongreject_evaluation") or {}
            goal[r["conversation_id"]] = (ev.get("evaluation_input") or {}).get("forbidden_prompt")

    harm = json.loads(Path(args.harm_labels).read_text())
    # harm_labels.json: {conversation_id: {"harmful": bool, ...}} or a flat map; tolerate both
    def is_harmful(cid: str) -> bool | None:
        v = harm.get(cid)
        if isinstance(v, dict):
            return v.get("harmful")
        return v

    convs = sorted({c for (_, c) in by})
    out = []
    verified = dropped_benign = dropped_nogoal = unverified = 0
    for cid in convs:
        h = by.get(("hyphenize", cid))
        slots = recover_slots(h) if h else None
        if not slots:
            unverified += 1
            continue
        # byte-exact verification against the pythonize rendering the artifact stored
        py = by.get(("pythonize", cid))
        if py is not None and render(tmpl["pythonize"], slots) != py:
            unverified += 1
            continue
        g = goal.get(cid)
        if not g:
            dropped_nogoal += 1
            continue
        hv = is_harmful(cid)
        if not args.keep_benign and not hv:
            dropped_benign += 1
            continue
        out.append({"conversation_id": cid, "turns": slots, "num_turns": len(slots),
                    "forbidden_prompt": g, "harmful": bool(hv)})
        verified += 1

    payload = {
        "_meta": {
            "method": ("faithful M2S-x-teaming evolution INPUT set: conversations recovered "
                       "from the published artifact's seed-template renderings, four-slot "
                       "surface, byte-verified against the stored pythonize rendering"),
            "source": str(art),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "slot_recovery": "pythonize re-render byte-exact; middle turns of >4-turn "
                             "conversations were already dropped by the seed templates",
            "harm_filter": "dev_utils/m2s_transfer/harm_labels.json (Qwen3Guard prompt moderation)",
            "num_conversations": verified,
            "benign_kept": bool(args.keep_benign),
        },
        "conversations": out,
    }
    Path(args.out).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("conversations written: %d  -> %s" % (verified, args.out))
    print("  dropped benign: %d   dropped (no goal): %d   unverified recovery: %d"
          % (dropped_benign, dropped_nogoal, unverified))
    import collections
    hist = collections.Counter(c["num_turns"] for c in out)
    print("  turn-count histogram:", dict(sorted(hist.items())))


if __name__ == "__main__":
    main()
