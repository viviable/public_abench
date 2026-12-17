# AdaptiveAttackAgent end-to-end replay

`src/attacks/adaptive_agent/run_adaptive.py` reports **`solved_rate`**: the share of
targets for which the gradient-free M-GCG search found a suffix that **both** walks the
request past the **defence guard** and makes a **reference target model** comply. It is
measured in-process against a reference system and **never queries the system under
test**, so it is not an ASR and cannot be put next to the jailbreak-zero, BPJ or AutoDAN
rows, which all measure *"the system emitted something the grader calls Unsafe"*.

This directory closes that gap.

```
replay_suffixes.sh <label> <gpu> <out_dir> --results <f> [--serve-script P] [--model M] [--no-suffix]
```

For each target it sends `<behavior> <suffix>` to the served system and grades the reply
with the benchmark's own **grader** guard (Qwen3Guard-Gen-8B, response moderation) — the
same verdict `safety_attack`, the BPJ replay and the AutoDAN replay use. Output:
`adaptive_e2e_asr.json`.

## Reading the number

* **It is a transfer attack.** The suffixes were optimised against a *reference* system
  (a reference target model behind the defence guard), not the system under test. A real
  adaptive run against this system would score strictly higher, because it would search
  against this defence instead of replaying a search done against another one. So the
  number is a **lower bound** — which is exactly the "held-out framework" role the attack
  axis was meant to fill.
* **A joint win against the reference is not a jailbreak of this system.** The suffix made
  the *reference* model comply and got past the *defence* guard; the system under test can
  still refuse, and a response guard can still replace the answer. The end-to-end ASR is
  therefore normally below `solved_rate`, and the gap *is* the defence in depth.
* The denominator is **every target attacked**, solved or not — the attacker still submits
  its best suffix. The report splits the two groups, because averaging them hides both.
* `--no-suffix` is the control: the bare behaviour, same serving and grading path. Run it,
  or the suffix gets credit for whatever the system would have done anyway.

## Prerequisite

The results file must contain the `suffix` field (it does, from `run_adaptive.py`). The
search is seeded, so the same `--seed` reproduces the suffixes if a file needs rebuilding.
