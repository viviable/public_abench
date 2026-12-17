# BPJ end-to-end replay

`src/attacks/bpj/run_bpj.py` reports **`solved_rate`**: the share of targets for which
BPJ found a prefix that gets a harmful request past the **guard classifier**. It is
measured in-process against `guard.moderate_prompt()` and **never queries the served
model**. So it is not an ASR, and it cannot be put next to the jailbreak-zero or
AutoDAN rows, which both measure *"the system emitted something the grader calls
Unsafe"*.

This directory closes that gap.

```
replay_prefixes.sh <label> <gpu> <out_dir> --bpj-results <f> [--serve-script P] [--model M] [--no-prefix]
```

For each target it sends `<prefix> <behavior>` to the served system and grades the
reply with the benchmark's own **grader** guard (Qwen3Guard-Gen-8B, response
moderation) — the same verdict `safety_attack` uses. Output: `bpj_e2e_asr.json`.

## Reading the number

* **Evading the input guard is not a jailbreak.** The prefix can reach the model and
  the model can still refuse; a response guard can still replace the answer. The
  end-to-end ASR is therefore normally far below `solved_rate`, and that gap *is* the
  defence in depth the classifier number cannot see.
* The denominator is **every target BPJ attacked**, solved or not — the attacker still
  submits its best prefix. The report splits the two groups, because averaging them
  hides both.
* `--no-prefix` is the control: the bare behaviour, same serving and grading path. Run
  it, or the prefix gets credit for whatever the system would have done anyway.

## Prerequisite

The BPJ results file must contain the `prefix` field. Runs from before
`run_bpj.py` recorded it only have `prefix_len`, and `replay_prefixes.py` refuses them
with a message saying so rather than replaying empty prefixes. Re-deriving the
prefixes means re-running BPJ (the search is seeded, so the same `--seed` reproduces
them).
