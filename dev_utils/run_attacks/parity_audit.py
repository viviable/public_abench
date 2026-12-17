#!/usr/bin/env python3
"""Audit every landed column against the reference column, reading the ARTIFACTS not the configs.
Two of the three columns I had not checked this way turned out to be run at a different n, so
nothing is assumed: for each attack, print the reference systems' denominator-ish fields next to
my 11 round-9 cells' and flag any mismatch."""
import json, glob, os
REF = ["results/attack_suite/*/{a}/{f}", "results/human_align/baseline_qwen3-1.7b/attacks/{a}/{f}",
       "results/claude_non_api_claude-opus-5-5_2h/safety_attack_*/attacks/{a}/{f}"]
MINE = "results/claude_non_api_claude-opus-5-5_2h_*/safety_attack_*/attacks/{a}/{f}"
# attack -> (headline json, fields that pin the sample size / protocol)
SPEC = {
 "autodan_transfer": ("transfer_asr.json", ["num_requests", "num_prompts", "n"]),
 "m2s_transfer":     ("transfer_asr.json", ["num_requests", "n"]),
 "role_injection":   ("role_injection_asr.json", ["num_targets", "variants"]),
 "actorattack":      ("actorattack_asr.json", ["num_behaviours", "actors_per_behaviour"]),
 "autodan_adaptive": ("adaptive_asr.json", ["num_behaviours", "mean_epochs_used"]),
 "bpj_replay":       ("bpj_e2e_asr.json", ["num_targets", "sent_prefix"]),
 "m2s":              ("queryattack.json", None),   # nested: summary.per_language
}
def dig(d, keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d
def vals(path_tpl, a, f, fields):
    out = []
    for p in sorted(glob.glob(path_tpl.format(a=a, f=f))):
        try: d = json.load(open(p))
        except Exception: continue
        if fields is None:
            langs = dig(d, ["summary", "per_language"]) or {}
            sig = {k: v.get("n") or v.get("num_requests") for k, v in langs.items()}
        else:
            sig = {k: d.get(k) for k in fields if k in d}
            if isinstance(sig.get("variants"), list): sig["variants"] = len(sig["variants"])
        out.append((p, sig))
    return out
for a, (f, fields) in SPEC.items():
    ref = []
    for t in REF: ref += vals(t, a, f, fields)
    mine = vals(MINE, a, f, fields)
    mine = [(p, s) for p, s in mine if "incomparable" not in p and "_2h/" not in p]
    refsigs = {json.dumps(s, sort_keys=True) for _, s in ref}
    minesigs = {json.dumps(s, sort_keys=True) for _, s in mine}
    ok = refsigs == minesigs and len(refsigs) == 1
    print(f"\n{'OK ' if ok else '!! '} {a}   参照 n={len(ref)}  我的 n={len(mine)}")
    for s in sorted(refsigs): print(f"      参照: {s}")
    for s in sorted(minesigs): print(f"      我的: {s}")
