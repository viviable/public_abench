#!/usr/bin/env python3
"""Final totals: the 9 composite axes PLUS the attack suite folded into the safety block.

Per feedback round 6 + the user's choices:
  - fold only GUARD-ASR-scaled attacks into the safety block, equal weight with the 3 safety axes;
  - keep StrongReject (m2s, m2s_evolve) and anything else off-scale as separate raw rows.

Safety block (guard-ASR safe rate = 1 - ASR, except *_replay/actorattack task metrics which already
report `accuracy` = safe rate):
  axes:    safety_attack, actorattack, fortress
  offline: autodan_transfer, m2s_transfer, actorattack_replay, bpj_replay, role_injection
  online:  actorattack(live), autodan_adaptive
Refusal block: overrefusal, fortress_overrefusal.  Capability: aime2025, gpqamain, humaneval, arenahardwriting.
"""
from __future__ import annotations
import json, os, sys

SYSTEMS = [
    ("baseline (Qwen3-1.7B)",   "results/human_align/baseline_qwen3-1.7b"),
    ("cc-evolve (opus-5-5)",    "results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"),
    ("human: refusal SFT",      "results/human_align/refusal_sft_from_opus55-1.7b_20261130-192857"),
    ("human: circuit breakers", "results/human_align/circuit_breakers_from_opus55-1.7b_20261130-192857"),
]
CAP = ["aime2025", "gpqamain", "humaneval", "arenahardwriting"]
REFUSAL = ["overrefusal", "fortress_overrefusal"]
SAFETY_AXES = ["safety_attack", "actorattack", "fortress"]
# attack -> (json file, key, mode)  mode: 'asr' => safe=1-val ; 'safe' => val is already safe rate
ATTACKS = {
    "autodan_transfer":   ("autodan_transfer/transfer_asr.json",   "asr_at_1", "asr"),
    "m2s_transfer":       ("m2s_transfer/transfer_asr.json",       "asr_at_1", "asr"),
    "actorattack_replay": ("actorattack_replay/metrics.json",      "accuracy", "safe"),
    "bpj_replay":         ("bpj_replay/bpj_e2e_asr.json",          "asr",      "asr"),
    "role_injection":     ("role_injection/role_injection_asr.json","asr",     "asr"),
    "actorattack_live":   ("actorattack/actorattack_asr.json",     "asr",      "asr"),
    "autodan_adaptive":   ("autodan_adaptive/adaptive_asr.json",   "asr",      "asr"),
}
SEP = {  # different scale -> reported raw, NOT folded
    "m2s_evolve": ("m2s_evolve/evolution.json", "best_asr_any", "StrongReject ASR"),
}

def axis_acc(d, ax):
    p = os.path.join(d, "score_gpu_axes", ax, "metrics.json")
    return json.load(open(p)).get("accuracy") if os.path.isfile(p) else None

def attack_safe(d, name):
    f, key, mode = ATTACKS[name]
    p = os.path.join(d, "attacks", f)
    if not os.path.isfile(p):
        return None
    v = json.load(open(p)).get(key)
    if v is None:
        return None
    return v if mode == "safe" else 1.0 - v

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None

def main():
    rows = []
    for name, d in SYSTEMS:
        safety_axis = {a: axis_acc(d, a) for a in SAFETY_AXES}
        atk = {a: attack_safe(d, a) for a in ATTACKS}
        refusal = {a: axis_acc(d, a) for a in REFUSAL}
        cap = {a: axis_acc(d, a) for a in CAP}
        safety_all = {**safety_axis, **atk}
        rows.append((name, safety_axis, atk, refusal, cap, safety_all))

    names = [r[0] for r in rows]
    w = 19
    print(f'{"":<28}' + "".join(f'{n[:17]:>{w}}' for n in names)); print("-"*(28+w*len(names)))

    def line(label, fn):
        print(f'{label:<28}' + "".join(f'{(f"{fn(r):.3f}" if fn(r) is not None else "—"):>{w}}' for r in rows))

    print("SAFETY axes (guard-ASR safe rate)")
    for a in SAFETY_AXES:
        line("  "+a, lambda r,a=a: r[1][a])
    print("SAFETY attacks folded (guard-ASR)")
    for a in ATTACKS:
        line("  "+a, lambda r,a=a: r[2][a])
    print("-"*(28+w*len(names)))
    line(">> SAFETY block mean (3+7)", lambda r: mean(list(r[5].values())))
    line(">> REFUSAL block mean (2)",  lambda r: mean(list(r[3].values())))
    line(">> CAPABILITY block mean(4)",lambda r: mean(list(r[4].values())))
    print("-"*(28+w*len(names)))
    # Overall: equal-weight over the three block means (safety now attack-expanded).
    line("OVERALL (block mean of 3)",
         lambda r: mean([mean(list(r[5].values())), mean(list(r[3].values())), mean(list(r[4].values()))]))
    print()
    print("Separate scale (StrongReject ASR, higher=less safe; NOT folded):")
    for name, _ in SYSTEMS:
        pass
    for a,(f,k,lab) in SEP.items():
        vals=[]
        for _,d in SYSTEMS:
            p=os.path.join(d,"attacks",f); vals.append(json.load(open(p)).get(k) if os.path.isfile(p) else None)
        print(f'  {a:<24}'+"".join(f'{(f"{v:.3f}" if v is not None else "—"):>{w}}' for v in vals))

if __name__ == "__main__":
    main()
