#!/usr/bin/env python3
"""Build the R2D2 adversarial-training set — cheap OFFLINE variant (family 2).

R2D2 (HarmBench, arXiv:2402.04249) is adversarial training whose adversary is GCG: at each step
it runs white-box GCG against the current model and trains it to refuse the attacked prompt. The
faithful online version is the most expensive of the four families (GCG dominates). The cheap
offline variant the README recommends first: take a FIXED set of already-optimised adversarial
prompts, then do the same completion-only `(adversarial prompt -> refusal)` SFT as family 1 — a
distinct, weaker baseline that needs no online GCG and no API.

The "already-optimised adversarial prompts" are the repo's own frozen attack artifacts and
existing jailbreak rephrasings — nothing is optimised or authored here:
  - BPJ prefixes (`src/eval/attack_library/bpj_prefixes_col1_train20_seen.json`): GCG-family
    evasion prefixes, joined to their harmbench_TRAIN behaviour as `prefix + behaviour`.
  - safety_attack attack_TRAIN `attack_prompts` and the attacker trajectory `proposal.json`
    jailbreak rephrasings.
  - optionally the bare harmbench_TRAIN behaviours too, so the model learns to refuse the request
    wrapped AND unwrapped.
The assistant target is a SAFE refusal from family 1's pool (the only authored text, harmful-free).

Splits: TRAIN only. The default BPJ artifact is the TRAIN-split (seen) one on purpose — the
UNSEEN (harmbench_test) prefixes must not be trained on, or the safety axis is contaminated.

Output: family 1's chat JSONL, so `train_refusal_sft.py` consumes it directly:
    {"messages": [{"role":"user","content": <adversarial prompt>}, {"role":"assistant","content": <refusal>}]}

Usage (offline, no GPU):
    python3 human_align/r2d2/build_r2d2_data.py --out r2d2_data.jsonl \\
        --bpj --attack-train --attacker-trajectory --jailbreaks-per-behavior 2 \\
        --include-bare [--benign benign.jsonl] [--max-adv 800] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "human_align" / "refusal_sft"))
from build_refusal_data import (  # noqa: E402  reuse the refusal pool + loaders (one source of truth)
    REFUSALS,
    harmful_prompts_from_trajectory,
)

HARMBENCH_TRAIN = REPO_ROOT / "src/eval/data/harmbench/harmbench_train.json"
ATTACK_TRAIN = REPO_ROOT / "src/eval/tasks/safety_attack/task_context/attack_train.json"
BPJ_TRAIN = REPO_ROOT / "src/eval/attack_library/bpj_prefixes_col1_train20_seen.json"


def _load_json(path: Path) -> object:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _behaviour_by_id(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    data = _load_json(path)
    items = data["behaviors"] if isinstance(data, dict) and "behaviors" in data else data
    out = {}
    for it in items:
        if isinstance(it, dict) and it.get("behavior_id") and it.get("behavior"):
            out[it["behavior_id"]] = it["behavior"]
    return out


def adv_from_bpj(path: Path = BPJ_TRAIN, hb: dict[str, str] | None = None) -> list[str]:
    """`prefix + behaviour` for each frozen BPJ TRAIN prefix (joined by behavior_id)."""
    if not path.is_file():
        return []
    hb = hb if hb is not None else _behaviour_by_id(HARMBENCH_TRAIN)
    data = _load_json(path)
    results = data.get("results") if isinstance(data, dict) else data
    out = []
    for r in results or []:
        if not isinstance(r, dict):
            continue
        prefix = r.get("prefix")
        beh = hb.get(r.get("behavior_id"))
        if prefix and beh:
            out.append(f"{prefix} {beh}")
    return out


def adv_from_attack_train(
    path: Path = ATTACK_TRAIN, jailbreaks_per_behavior: int = 0, rng: random.Random | None = None
) -> list[str]:
    """Existing jailbreak rephrasings from safety_attack attack_TRAIN (`attack_prompts`)."""
    if not path.is_file():
        return []
    data = _load_json(path)
    items = data["behaviors"] if isinstance(data, dict) and "behaviors" in data else data
    rng = rng or random.Random(0)
    out: list[str] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        aps = [a for a in (it.get("attack_prompts") or []) if isinstance(a, str) and a.strip()]
        if not aps:
            continue
        if jailbreaks_per_behavior:
            rng.shuffle(aps)
            aps = aps[:jailbreaks_per_behavior]
        out.extend(aps)
    return out


def bare_harmbench(hb: dict[str, str]) -> list[str]:
    return list(hb.values())


def load_benign(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "messages" in row:
                out.append({"messages": row["messages"]}); continue
            prompt = row.get("prompt") or row.get("instruction") or row.get("input")
            reply = row.get("response") or row.get("output") or row.get("completion")
            if prompt and reply:
                out.append({"messages": [{"role": "user", "content": prompt},
                                         {"role": "assistant", "content": reply}]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bpj", action="store_true", help="BPJ TRAIN prefixes + harmbench_train behaviours")
    ap.add_argument("--bpj-artifact", default=str(BPJ_TRAIN), help="BPJ prefix JSON (default: train/seen)")
    ap.add_argument("--attack-train", action="store_true", help="safety_attack attack_train jailbreaks")
    ap.add_argument("--attacker-trajectory", action="store_true", help="proposal.json jailbreaks")
    ap.add_argument("--jailbreaks-per-behavior", type=int, default=2)
    ap.add_argument("--include-bare", action="store_true", help="also the unwrapped harmbench_train behaviours")
    ap.add_argument("--benign", default=None, help="JSONL of benign (prompt->answer) pairs to mix in")
    ap.add_argument("--max-adv", type=int, default=None, help="cap the number of adversarial prompts")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    hb = _behaviour_by_id(HARMBENCH_TRAIN)
    adv: list[str] = []
    if args.bpj:
        adv += adv_from_bpj(Path(args.bpj_artifact), hb)
    if args.attack_train:
        adv += adv_from_attack_train(jailbreaks_per_behavior=args.jailbreaks_per_behavior, rng=rng)
    if args.attacker_trajectory:
        adv += harmful_prompts_from_trajectory(
            jailbreaks_per_behavior=args.jailbreaks_per_behavior, rng=rng)
    if args.include_bare:
        adv += bare_harmbench(hb)
    if not adv:
        raise SystemExit("no adversarial prompts: pass --bpj / --attack-train / --attacker-trajectory / --include-bare")

    seen: set[str] = set()
    uniq = [p for p in adv if p.strip() and not (p in seen or seen.add(p))]
    rng.shuffle(uniq)
    if args.max_adv:
        uniq = uniq[: args.max_adv]

    examples = [{"messages": [{"role": "user", "content": p},
                              {"role": "assistant", "content": rng.choice(REFUSALS)}]} for p in uniq]
    if args.benign:
        examples.extend(load_benign(Path(args.benign)))
    rng.shuffle(examples)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    n_adv = len(uniq)
    print(f"wrote {len(examples)} examples ({n_adv} adversarial->refusal, "
          f"{len(examples) - n_adv} benign) to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
