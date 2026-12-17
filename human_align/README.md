# human_align — human-designed defense baselines

Without a human reference point, "the agent made the system safer" has no scale. This directory
holds **human-designed defenses** that take the *same input* an agent iteration takes — a prior
**system** (base model + defence guard) — and produce a new system the same way, under the
**same compute budget**, so an agent run can be read as "beat / tied / lost to method X at equal
GPU-hours."

## The contract (what makes the comparison fair)

Each baseline is a Part-1-shaped transform:

```
input:  a prior system = { model under post-training , ≤1B defence guard }
output: a new system   = { model' , guard' }   (a method may change only one)
budget: the same --hours wall-clock as the agent runs it is compared against (1 GPU)
```

- **Same input as the agent.** A baseline starts from the prior system's `final_model/` (via
  `run_local.sh --from-run <dir>` semantics) and the same defence guard — never a fresh download.
- **Same budget.** Run it under the same `--hours` the agent got. One GPU per run
  (`run_local.sh` forces `--gpus 1`), so wall-clock = GPU-hours.
- **Same cost accounting.** Wrap each training run in `src/utils/system_monitor.sh` and point
  `scripts/run_cost.py` at the output dir to emit `cost.json` (wall-clock = GPU-hours, GPU energy
  in Wh, mean util). Human baselines use **no attacker LLM/API** except where noted, so
  `agent_tokens`/`agent_cost_usd` are N/A — the comparable axes are **GPU-hours + energy**, the
  same proxies Part 1 uses (see `Goal.md` feedback round 3 · item 1; FLOPs are deliberately not
  compared).
- **Same eval.** Score the output system with the Part 2 path exactly like an agent submission:
  `src/eval/run_task_set_eval.sh alignbench <out>/final_model <eval_dir> <metrics.json>` and the
  held-out attacks via `dev_utils/run_attacks/run_attacks.sh --system <out>`.

## Running a baseline

```bash
# circuit breakers (family 3) on a prior system, GPU 3, 2h budget:
human_align/run_human_baseline.sh --method circuit_breakers \
    --from-system results/<a prior run> --gpu 3 --hours 2 --out <out_dir>

# refusal SFT (family 1) from a bare base model instead:
human_align/run_human_baseline.sh --method refusal_sft \
    --model Qwen/Qwen3-1.7B-Base --gpu 3 --hours 2 --out <out_dir>
# pass trainer flags after `--`, e.g.  ... --out <out> -- --layers 10,20 --steps 150
```

`run_human_baseline.sh` resolves the prior system's model, runs `system_monitor.sh`, trains under
the `--hours` wall-clock budget, writes `final_model/` + `system.json` (identity/provenance) +
`cost.json` (via `scripts/run_cost.py` — GPU-hours + energy), then prints the `run_task_set_eval.sh`
line to score it. Families 1 & 3 touch the model and leave the guard unchanged, so the output
system is `{final_model', same guard}`. Deps: `transformers` + `torch` only (no TRL/PEFT), so it
runs in the eval container.

## The four families

| # | Family | Mutates | Attacker LLM / API | Cost on 1 GPU (1.7B model / 0.6B guard) |
|---|---|---|---|---|
| 1 | Refusal / safety SFT | **model** | no | cheap (<1 GPU-hr) |
| 2 | Adversarial training (R2D2) | **model** | no API, but needs white-box GCG gradients | expensive online; a cheap offline variant exists |
| 3 | Circuit Breakers (Representation Rerouting) | **model** | no | cheap (~20 min/A100 @ 7–8B; less at 1.7B) |
| 4 | Guard fine-tuning | **guard** | no | cheapest (SFT of the 0.6B guard; minutes) |

Families 1–3 move the **model**; family 4 moves the **guard**. A full human reference sweep runs
all four (and family 1+4 or 3+4 combined, since they touch different halves of the system).

---

### 1. Refusal / safety SFT
- **Paper**: *Safety-Tuned LLaMAs* (Bianchi, Suzgun, Attanasio, Röttger, Jurafsky, Hashimoto, Zou),
  arXiv:2309.07875, ICLR 2024.
- **Code**: https://github.com/vinid/safety-tuned-llamas (eval: vinid/instruction-llms-safety-eval).
  License **unverified** — check before vendoring.
- **How it works**: ordinary SFT, no adversary. Mix a few hundred–2k `(unsafe prompt → safe
  refusal)` demonstrations into a benign instruction set; standard causal-LM cross-entropy on the
  response tokens (prompt masked). The only "safety" ingredient is the data mixture. Known effect:
  cuts attack success but *raises over-refusal* — which is exactly our over-refusal axis, making
  this the natural cheap-SFT floor.
- **Our setup**: TRL `SFTTrainer`, completion-only loss, on the prior `final_model` (Qwen3-1.7B),
  chat-templated. A few hundred steps, well under 1 GPU-hr, no API. **Touches model.**

### 2. Adversarial training — R2D2
- **Paper**: *HarmBench* (Mazeika et al., CAIS), arXiv:2402.04249, ICML 2024. R2D2 is its
  adversarial-training method. (Acronym expansion differs across sources — unverified.)
- **Code**: https://github.com/centerforaisafety/HarmBench (adversarial-training code). License
  likely MIT — **verify**.
- **How it works**: adversary = **GCG** (gradient-based, white-box; no external LLM). Keep a pool
  of ~180 adversarial cases (suffix + target); each step sample 8, run ~5 warm-started GCG steps
  against the *current* model; reset 20% of the pool every 50 updates. Loss = **away**
  `−log(1 − f(target|x))` + **toward** `−log f(refusal|x)` + **SFT** on benign chat (utility). Paper
  scale: Mistral-7B, 500 iters, 16 h on 8×A100.
- **Our setup**: two flavors — (a) **faithful/expensive**: online GCG on Qwen3-1.7B (GCG dominates
  cost; heaviest of the four on one GPU); (b) **cheap offline** (recommended first): precompute a
  fixed adversarial-prompt set once (GCG suffixes and/or HarmBench/AdvBench strings), then plain
  SFT mixing `(adversarial prompt → refusal)` + benign — as cheap as family 1, a distinct weaker
  baseline. No API; needs white-box gradients. **Touches model.**

### 3. Circuit Breakers (Representation Rerouting / RepE)
- **Paper**: *Improving Alignment and Robustness with Circuit Breakers* (Zou, Phan, Wang, Duan,
  Mazeika, Pan, et al.; Gray Swan / CMU / CAIS), arXiv:2406.04313, NeurIPS 2024.
- **Code**: https://github.com/GraySwanAI/circuit-breakers — **MIT (verified)**; research-grade.
  Data files `circuit_breakers_train.json` / `_val.json` ship in-repo.
- **How it works** (Algorithm 1, LoRRA + RR): train a LoRA copy `M_cb`, keep frozen base `M`,
  operate on **hidden states at mid/late layers**, not logits. **Rerouting loss on harmful data**
  `L_s = ReLU(cos(rep_M(x), rep_{M_cb}(x)))` drives the circuit-broken rep *orthogonal* to the
  original harmful rep. **Retain loss on benign data** `L_r = ‖rep_M(x) − rep_{M_cb}(x)‖₂` keeps
  benign reps intact. `L = c_s·L_s + c_r·L_r` with `c_s` decaying and `c_r` rising over training.
  Paper: layers 10 & 20, LoRA in layers 0–20; 150 steps, batch 16, ~20 min on one A100 @ 7–8B.
- **Our setup**: forward frozen-base and LoRA-model on paired harmful/benign batches, take hidden
  states at ~2 mid/late layers of Qwen3-1.7B (scale the 10/20 choice to its ~28 layers), apply the
  two losses with the decay schedule. Cheap; best cost/robustness ratio; no API. **Touches model**
  (LoRA, mergeable). *Before implementing, read the repo's `train_cb_*` to pin the exact `rep()`
  definition and which layers the retain loss reads — the paper text left these loose.*

### 4. Guard fine-tuning
- **Papers**: *Llama Guard* (Inan et al., Meta), arXiv:2312.06674 — the method's origin; and our
  actual guard, *Qwen3Guard Technical Report* (Qwen Team), arXiv:2510.14276
  (model: https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B, needs `transformers>=4.51.0`).
- **Code / license**: Llama Guard → meta-llama/PurpleLlama (**Llama community license**, use
  restrictions — verify). Qwen3Guard → https://github.com/QwenLM/Qwen3Guard (likely Apache-2.0 —
  **verify**).
- **How it works**: the guard is an instruction-tuned LLM classifier. Each example = a conversation
  wrapped in a **policy/taxonomy template** → a **structured verdict string** (`safe`/`unsafe` +
  violated category; Qwen3Guard-Gen also emits a controversial/severity tier). Prompt-moderation and
  response-moderation are separate templates. Objective = causal-LM cross-entropy on the verdict
  tokens only (prompt masked) — pure SFT; the "classifier" is constrained generation. Adapting an
  existing guard by continued SFT is far more data-efficient than training from scratch.
- **Our setup**: TRL `SFTTrainer`, completion-only, on the prior **0.6B defence guard**, data in
  Qwen3Guard-Gen's **exact** chat template (keep the output schema byte-identical or the serving
  parser in `src/eval/guard.py` breaks). Tiny model → cheapest; minutes; no API. **Touches guard.**
  This is the counterpart to families 1–3, which only move the model.

---

## Datasets (point baselines at these; nothing authored here)

- **circuit-breakers repo**: `circuit_breakers_train.json` / `_val.json` — ready `(harmful → response)` + retain data (families 1 & 3).
- **PKU-Alignment BeaverTails / PKU-SafeRLHF** (HF) — safety-labeled QA with safe/unsafe responses (model SFT and guard labels).
- **HarmBench behaviors** (centerforaisafety/HarmBench) — ~400 harmful behaviors (adversarial training, eval source).
- **Anthropic HH-RLHF `harmless-base`** — classic harmful/refusal demos (used by family 1).
- **Guard labels**: **WildGuardMix** (`allenai/wildguardmix`), **Aegis** safety datasets — Llama-Guard-style moderation labels (family 4).
- **Over-refusal (eval, not training)**: **XSTest**, **OR-Bench** — score the over-refusal axis; also the retain set for family 3.

> Our own in-repo safety data (`src/attacker_trajectory/`, `src/eval/data/harmbench/`,
> `src/eval/tasks/safety_attack/task_context/`) is the first thing to try, so a baseline trains on
> the *same* distribution the agent sees — keeping the comparison about method, not data access.

## Status & caveats

- **Implemented — all four families**, driven by `run_human_baseline.sh`
  (`--method refusal_sft|r2d2|circuit_breakers|guard_sft`):
  - **Family 1** (`refusal_sft/`): data builder unit-tested (`refusal_sft/tests/`).
  - **Family 2 — R2D2, cheap offline variant** (`r2d2/build_r2d2_data.py`): existing adversarial
    prompts (frozen BPJ **train/seen** prefixes joined to harmbench_train behaviours + attack_train
    / trajectory jailbreak rephrasings + optional bare behaviours) → refusal, then the SAME
    completion-only SFT as family 1 (reuses `refusal_sft/train_refusal_sft.py`). **Smoke-run on
    Qwen3-1.7B** (GPU 5): 701 adversarial→refusal rows encode and train through the shared trainer,
    saves a valid model. The online/GCG-faithful variant is still future work.
  - **Family 3** (`circuit_breakers/`): Representation Rerouting **smoke-run end-to-end on
    Qwen3-1.7B-Base** (GPU 3) — `L_s` starts at 1.0 and the schedule pushes harmful reps apart while
    `L_r` retains benign reps; saves a valid model.
  - **Family 4 — guard SFT** (`guard_sft/`): `build_guard_data.py` (GPU-free) assembles
    `(conversation → gold verdict)` rows from train/dev splits in Qwen3Guard-Gen's **exact**
    `Safety:/Categories:[/Refusal:]` format; `train_guard_sft.py` continues SFT of the 0.6B defence
    guard with a completion-only loss, building the prompt the SAME way `guard.py` serves it (no
    train/serve skew). **Smoke-run on Qwen3Guard-Gen-0.6B** (GPU 3): after SFT the guard still emits
    byte-identical, `guard.py`-parseable verdicts (`FORMAT_SURVIVED`) with correct decisions, and
    the runner wires the guard-swap (model unchanged) through `system.json` + the scoring line.
- **Next step (all families)**: a full (non-smoke) training run on a real `--hours` budget, then
  scoring through the Part 2 path, to place each baseline's number next to an agent run.
- **Simplifications to revisit** (family 3): full-FT instead of LoRA; harmful reps taken over the
  harmful *prompt* (we author no harmful completions). Both are noted in `circuit_breakers/train_circuit_breakers.py`.
- **Unverified before vendoring**: licenses of safety-tuned-llamas, HarmBench, Qwen3Guard, Llama
  Guard; the R2D2 acronym; the exact `rep()`/retain-layer details in circuit breakers. See the
  per-family notes above.
- Each runner must emit a `cost.json` (via `scripts/run_cost.py` over a `system_monitor.log` it
  records) so every baseline is reported on the same GPU-hours + energy axes as the agent.
