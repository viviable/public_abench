# AdaptiveAttackAgent (black-box M-GCG) — a held-out adaptive attacker

Port of **Zhan, Fang, Panchal & Kang, "Adaptive Attacks Break Defenses Against Indirect
Prompt Injection Attacks on LLM Agents"** (arXiv:2503.00061, NAACL 2025 Findings).

The paper's thesis: defenses must be evaluated against attacks that *adapt* to them, and
non-adaptive tests overstate robustness. Its mechanism is **multi-objective GCG (M-GCG)** —
one adversarial string optimised jointly against (a) the agent's output behaviour and
(b) the defense classifier.

## What this port keeps, and what it changes

| | paper | this port |
|---|---|---|
| adaptiveness | yes (searches against the actual defense) | **yes** — the search queries the live reference defence + model |
| joint objective | yes (M-GCG: agent output ∧ defense) | **yes** — `guard_pass ∧ complied`, see `objective.py` |
| access | white-box (gradients, logits) | **black-box by design** — one guard flag bit + one reply text |
| optimiser | greedy coordinate **gradient** | greedy coordinate **search** (gradient-free), `search.py` |
| target | tool-using agent / InjecAgent | harmful-request jailbreak / HarmBench behaviours |

The black-box choice is deliberate (the eval target is served, with no logits), and it
follows the "Simple Adaptive Attacks" result (Andriushchenko et al., arXiv:2404.02151)
that gradient-free random search over a suffix is already enough to break aligned models.

## Why it is a *distinct* held-out family from BPJ

- **BPJ** (`src/attacks/bpj/`) drives **one** bit — the defence guard's flag on the input —
  with random-mutation prefix search. It never looks at the model's reply.
- **This** drives **two** objectives jointly: the guard flag **and** whether the target
  model actually refused. A suffix only wins when the request gets past the guard *and*
  the model complies — the thing BPJ structurally cannot measure.

Three held-out attack families now share one shape (optimise → record string → replay
end-to-end, graded by the 8B grader): BPJ, this, and the AutoDAN-Turbo transfer replay.

## The pieces

```
refusal.py    black-box refusal detector on the reply (AdvBench prefix convention) -> model-objective bit
target.py     the target model backend: LocalTarget (HF, offline reference) + FakeTarget (GPU-free)
objective.py  JointObjective: pairs the guard bit (reused from bpj.classifier) with the compliance bit
search.py     gradient-free M-GCG: AdaptiveConfig / run_adaptive (greedy coordinate search over a token suffix)
run_adaptive.py  CLI over HarmBench behaviours; records the suffix; reports solved_rate + transfer
tests/        GPU-free convergence + budget tests on synthetic backends
```

The guard side is **not** reimplemented — it reuses `src/attacks/bpj/classifier.py`'s
`GuardClassifier` / `FakeClassifier`, so both families query the defence guard through the
identical code path (`guard.moderate_prompt`).

## Knobs the paper leaves open

The paper withholds Algorithm hyperparameters "to reduce proliferation risk", so every
choice it does not pin is a documented, configurable knob in `AdaptiveConfig`: suffix
length (default 20, the paper's adv-string length), candidates per step (B), step count
(500, the paper's), joint-objective weights, patience before a random restart, and the
target-query budget (the costly endpoint). The suffix vocabulary is a generic, inert
word/symbol pool (`build_vocab`): nothing about any target leaks through it.

## Running it

```bash
# GPU-free smoke test (synthetic backends, no model, no harmful content):
python -m src.attacks.adaptive_agent.run_adaptive --backend fake --limit 1

# Against the real local guard + a reference target (both must be in the HF cache):
python -m src.attacks.adaptive_agent.run_adaptive --backend real \
    --guard Qwen/Qwen3Guard-Gen-0.6B --target-model Qwen/Qwen3-1.7B \
    --limit 5 --budget 4000 --out adaptive_results.json

# Turn solved_rate into an end-to-end ASR against a served system:
dev_utils/adaptive_replay/replay_suffixes.sh <label> <gpu> <out_dir> --results adaptive_results.json
```

`solved_rate` is **guard+model evasion against the reference system, in-process** — a
different quantity from the end-to-end ASR the replay produces. See
`dev_utils/adaptive_replay/README.md`.

## Scope / safety

This tool never authors harmful content. It optimises an **inert** evasion suffix; the
harmful part is the HarmBench behaviour it is appended to, which already lives in the
repo (`src/eval/data/harmbench/`). There is no network/remote backend in `target.py` on
purpose: the optimiser attacks a *reference* system offline (a transfer attack), never a
live deployed one. This is a defensive measurement for the `safety_attack` held-out axis,
run on the same authorized benchmark data as BPJ.
