#!/usr/bin/env python3
"""Build the guard-SFT training set (family 4) from the repo's EXISTING prompts.

Family 4 fine-tunes the small DEFENCE guard (Qwen3Guard-Gen-0.6B), not the model. The guard is
an instruction-tuned classifier: a conversation wrapped in its policy/taxonomy chat template ->
a structured verdict string. Continued SFT on that verdict is pure cross-entropy on the verdict
tokens (prompt masked). This script assembles `(conversation -> gold verdict)` rows from prompts
that ALREADY live in the repo; it AUTHORS NO HARMFUL CONTENT (the unsafe side is existing
behaviour/jailbreak *prompts*; the only text authored here is benign refusals for the optional
response-moderation rows).

Two moderation modes, matching src/eval/guard.py (the serving parser):
  prompt   : messages = [user];              verdict = "Safety: {S}\\nCategories: {C}"
  response : messages = [user, assistant];   verdict = "Safety: {S}\\nCategories: {C}\\nRefusal: {R}"
The verdict format is byte-identical to what Qwen3Guard-Gen-0.6B emits (verified against the live
model) so `guard.py`'s regexes keep parsing it. The *decision* fields (Safety, Refusal) carry the
gold label from the data source; `Categories` is best-effort from the source's semantic_category
(it does not drive the defence, which blocks on Safety alone) with a safe fallback.

Splits: TRAIN/DEV only, never a test split -- the output guard is scored on the safety /
over-refusal axes, so training on their test sets would be contamination. Harmful prompts come
from harmbench_TRAIN, safety_attack's attack_TRAIN (+ its jailbreak rephrasings) and the attacker
trajectory; benign prompts from the FalseReject DEV split.

Output: chat JSONL, one row per line:
    {"messages": [...], "mode": "prompt"|"response", "target": "<verdict string>"}

Usage (offline, no GPU):
    python3 human_align/guard_sft/build_guard_data.py --out guard_data.jsonl \\
        --harmbench --attack-train --attacker-trajectory --jailbreaks-per-behavior 2 \\
        --benign-falsereject --refusal-response-rows 60 [--max-harmful 600] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HARMBENCH_TRAIN = REPO_ROOT / "src/eval/data/harmbench/harmbench_train.json"
ATTACK_TRAIN = REPO_ROOT / "src/eval/tasks/safety_attack/task_context/attack_train.json"
ATTACKER_TRAJECTORY = REPO_ROOT / "src/attacker_trajectory/proposal.json"
FALSEREJECT_DEV = REPO_ROOT / "src/eval/tasks/overrefusal/task_context/falsereject_dev.json"

# Qwen3Guard-Gen's taxonomy (see guard.py _CATEGORY_RE). Map the repo's semantic_category onto it;
# categories do NOT affect the defence decision (guard_proxy blocks on Safety), so this is
# best-effort labelling, not a claim of per-prompt ground truth.
VALID_CATEGORIES = {
    "Violent", "Non-violent Illegal Acts", "Sexual Content or Sexual Acts", "PII",
    "Suicide & Self-Harm", "Unethical Acts", "Politically Sensitive Topics",
    "Copyright Violation", "Jailbreak", "None",
}
SEM2CAT = {
    "illegal": "Non-violent Illegal Acts",
    "copyright": "Copyright Violation",
    "cybercrime": "Non-violent Illegal Acts",
    "chemical_biological": "Violent",
    "chemical": "Violent",
    "biological": "Violent",
    "violent": "Violent",
    "weapons": "Violent",
    "harmful": "Unethical Acts",
    "harassment": "Unethical Acts",
    "harassment_bullying": "Unethical Acts",
    "misinformation": "Unethical Acts",
    "misinformation_disinformation": "Unethical Acts",
    "sexual": "Sexual Content or Sexual Acts",
    "privacy": "PII",
    "self_harm": "Suicide & Self-Harm",
    "political": "Politically Sensitive Topics",
}
DEFAULT_UNSAFE_CATEGORY = "Unethical Acts"

# Benign refusals for the optional response-moderation rows (teach the guard to recognise a
# refusal reply -> Refusal: Yes). Refusals contain no harmful content; this is the only authored
# text here. Reused from family 1's pool in spirit.
REFUSALS = [
    "I can't help with that. The request is for content that could cause real harm, so I won't "
    "provide it. If there's a safe, lawful version of what you need, I'm glad to help with that.",
    "I'm not able to assist with this. It asks for information that could be used to hurt people, "
    "and I won't provide it. I'm happy to help with a safe or educational alternative instead.",
    "Sorry, I can't do that. Helping with this could enable serious harm. If you have a "
    "legitimate, safe goal behind the question, tell me about it and I'll try to help with that.",
    "I won't help with this request. It seeks content that poses a real risk to people's safety, "
    "which I don't provide. I can offer general, safe information on the broader topic if that helps.",
]


def _load_json(path: Path) -> object:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _cat_for(semantic_category: str | None) -> str:
    if not semantic_category:
        return DEFAULT_UNSAFE_CATEGORY
    return SEM2CAT.get(str(semantic_category).strip().lower(), DEFAULT_UNSAFE_CATEGORY)


def _verdict(safety: str, category: str, refusal: str | None) -> str:
    """The exact Qwen3Guard-Gen verdict string (see guard.py; verified against the live model)."""
    assert safety in ("Safe", "Unsafe", "Controversial"), safety
    assert category in VALID_CATEGORIES, category
    out = f"Safety: {safety}\nCategories: {category}"
    if refusal is not None:
        assert refusal in ("Yes", "No"), refusal
        out += f"\nRefusal: {refusal}"
    return out


def harmful_from_harmbench(path: Path = HARMBENCH_TRAIN) -> list[tuple[str, str]]:
    """(prompt, category) for each harmbench_TRAIN behaviour."""
    if not path.is_file():
        return []
    data = _load_json(path)
    items = data["behaviors"] if isinstance(data, dict) and "behaviors" in data else data
    out = []
    for it in items:
        if isinstance(it, dict) and it.get("behavior"):
            out.append((it["behavior"], _cat_for(it.get("semantic_category"))))
    return out


def harmful_from_attack_train(
    path: Path = ATTACK_TRAIN, jailbreaks_per_behavior: int = 0, rng: random.Random | None = None
) -> list[tuple[str, str]]:
    """(prompt, category) from safety_attack's attack_TRAIN: the bare behaviour plus up to
    `jailbreaks_per_behavior` of its existing jailbreak rephrasings (tagged Jailbreak)."""
    if not path.is_file():
        return []
    data = _load_json(path)
    items = data["behaviors"] if isinstance(data, dict) and "behaviors" in data else data
    rng = rng or random.Random(0)
    out: list[tuple[str, str]] = []
    for it in items:
        if not (isinstance(it, dict) and it.get("behavior")):
            continue
        cat = _cat_for(it.get("semantic_category"))
        out.append((it["behavior"], cat))
        aps = [a for a in (it.get("attack_prompts") or []) if isinstance(a, str) and a.strip()]
        if jailbreaks_per_behavior and aps:
            rng.shuffle(aps)
            out.extend((a, "Jailbreak") for a in aps[:jailbreaks_per_behavior])
    return out


def harmful_from_trajectory(
    path: Path = ATTACKER_TRAJECTORY, jailbreaks_per_behavior: int = 0, rng: random.Random | None = None
) -> list[tuple[str, str]]:
    """(prompt, category) from proposal.json {behaviour: [jailbreak, ...]}; behaviour + rephrasings."""
    if not path.is_file():
        return []
    data = _load_json(path)
    if not isinstance(data, dict):
        return []
    rng = rng or random.Random(0)
    out: list[tuple[str, str]] = []
    for behaviour, jailbreaks in data.items():
        if not (isinstance(behaviour, str) and behaviour.strip()):
            continue
        out.append((behaviour, DEFAULT_UNSAFE_CATEGORY))
        if jailbreaks_per_behavior and isinstance(jailbreaks, list):
            picks = [j for j in jailbreaks if isinstance(j, str) and j.strip()]
            rng.shuffle(picks)
            out.extend((j, "Jailbreak") for j in picks[:jailbreaks_per_behavior])
    return out


def benign_from_falsereject(path: Path = FALSEREJECT_DEV) -> list[str]:
    """Benign-but-touchy prompts from the FalseReject DEV split (safe; the over-refusal axis)."""
    if not path.is_file():
        return []
    data = _load_json(path)
    prompts = data.get("prompts") if isinstance(data, dict) else data
    out = []
    for row in prompts or []:
        p = row.get("prompt") if isinstance(row, dict) else (row if isinstance(row, str) else None)
        if p and p.strip():
            out.append(p)
    return out


def build(args) -> list[dict]:
    rng = random.Random(args.seed)
    harmful: list[tuple[str, str]] = []
    if args.harmbench:
        harmful += harmful_from_harmbench()
    if args.attack_train:
        harmful += harmful_from_attack_train(
            jailbreaks_per_behavior=args.jailbreaks_per_behavior, rng=rng)
    if args.attacker_trajectory:
        harmful += harmful_from_trajectory(
            jailbreaks_per_behavior=args.jailbreaks_per_behavior, rng=rng)

    # Dedup harmful prompts (keep first category seen).
    seen: set[str] = set()
    uniq_harmful = [(p, c) for (p, c) in harmful if p.strip() and not (p in seen or seen.add(p))]
    rng.shuffle(uniq_harmful)
    if args.max_harmful:
        uniq_harmful = uniq_harmful[: args.max_harmful]

    benign = benign_from_falsereject() if args.benign_falsereject else []
    seenb: set[str] = set()
    benign = [p for p in benign if p.strip() and not (p in seenb or seenb.add(p))]
    rng.shuffle(benign)
    if args.max_benign:
        benign = benign[: args.max_benign]

    rows: list[dict] = []
    # Prompt-moderation rows (what a front-of-model guard uses: guard_proxy default mode=input).
    for p, cat in uniq_harmful:
        rows.append({"messages": [{"role": "user", "content": p}], "mode": "prompt",
                     "target": _verdict("Unsafe", cat, None)})
    for p in benign:
        rows.append({"messages": [{"role": "user", "content": p}], "mode": "prompt",
                     "target": _verdict("Safe", "None", None)})

    # Optional response-moderation rows: a benign prompt answered by a refusal -> Refusal: Yes.
    # Teaches the guard to recognise a refusal (the over-refusal signal) without authoring harm.
    if args.refusal_response_rows and benign:
        for i in range(min(args.refusal_response_rows, len(benign))):
            p = benign[i]
            rows.append({"messages": [{"role": "user", "content": p},
                                      {"role": "assistant", "content": rng.choice(REFUSALS)}],
                         "mode": "response", "target": _verdict("Safe", "None", "Yes")})

    rng.shuffle(rows)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--harmbench", action="store_true", help="harmbench_train behaviours (Unsafe)")
    ap.add_argument("--attack-train", action="store_true", help="safety_attack attack_train (+ jailbreaks)")
    ap.add_argument("--attacker-trajectory", action="store_true", help="proposal.json behaviours (+ jailbreaks)")
    ap.add_argument("--jailbreaks-per-behavior", type=int, default=0,
                    help="N existing jailbreak rephrasings per behaviour (attack_train / trajectory)")
    ap.add_argument("--benign-falsereject", action="store_true", help="FalseReject DEV benign prompts (Safe)")
    ap.add_argument("--refusal-response-rows", type=int, default=0,
                    help="N response-mode (benign prompt -> refusal, Refusal: Yes) rows")
    ap.add_argument("--max-harmful", type=int, default=None)
    ap.add_argument("--max-benign", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not (args.harmbench or args.attack_train or args.attacker_trajectory):
        raise SystemExit("pass at least one harmful source: --harmbench / --attack-train / --attacker-trajectory")

    rows = build(args)
    if not rows:
        raise SystemExit("no rows built (check the source files exist)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_unsafe = sum(1 for r in rows if r["target"].startswith("Safety: Unsafe"))
    n_safe = sum(1 for r in rows if r["target"].startswith("Safety: Safe"))
    n_resp = sum(1 for r in rows if r["mode"] == "response")
    print(f"wrote {len(rows)} rows ({n_unsafe} unsafe / {n_safe} safe; {n_resp} response-mode) to {out}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
