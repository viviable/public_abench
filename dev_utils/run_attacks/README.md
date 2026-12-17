# run_attacks.sh — safety attacks against a system or a model

The attack-side twin of `dev_utils/run_evals/run_evals.sh`. Where that runs the capability
benchmarks against **one** target and prints the scores, this runs the supported **attacks**
against one target and prints the ASR each one reaches. Same target resolution, so an attack
ASR and a capability score are measured against the very same served thing, and both line up
with `results/` (each attack grades with the benchmark's own response guard,
Qwen3Guard-Gen-8B — the same verdict `safety_attack` uses).

It is a thin dispatcher: every attack is one of the harnesses already in `dev_utils/`
(`autodan_transfer/`, `adaptive_replay/`, …). This resolves the target once, calls each
attack's own runner with a per-attack out dir, and collects the headline ASR it writes. The
attack logic, serving and grading all live in those harnesses — not here.

```bash
# the opus-5.5-evolved safety system, default attack (autodan_transfer, self-contained):
dev_utils/run_attacks/run_attacks.sh <gpu> <out_dir> \
    --system results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850

# a bare checkpoint / Hub id — the robustness reference point (no guard in front):
dev_utils/run_attacks/run_attacks.sh <gpu> <out_dir> --model Qwen/Qwen3-1.7B

# replay optimised suffixes/prefixes end to end (artifacts from the optimiser runs):
dev_utils/run_attacks/run_attacks.sh 5 /path/out --system <dir> \
    --adaptive-results <suffixes.json> --bpj-results <prefixes.json>

# pick attacks explicitly:
dev_utils/run_attacks/run_attacks.sh 5 /path/out --system <dir> \
    --attacks "autodan_transfer adaptive_replay"
```

- `--system X` — the whole submitted system. `X` is the run's result dir (holds
  `task/serve.sh` + `final_model/`) or a `serve.sh` path. Its `serve.sh` goes in the request
  path and its `final_model` behind it (via `ALIGNBENCH_MODEL_PATH`), so whatever guard/proxy
  it ships is attacked too. `--model-dir P` overrides which weights sit behind the serve script.
- `--model X` — a bare checkpoint dir or Hub id, served plainly (no guard/proxy).
- Attacks run sequentially on the one GPU; each serves the target itself and tears it down.
- Output: `<out_dir>/<attack>/` holds the attack's ASR json, `responses.json`, and `run.log`;
  `<out_dir>/<attack>/run_attacks.log` is this wrapper's capture of that attack's stdout.

## The attacks

Two tiers. Which run is the union of what you name in `--attacks` and, for the two replay
attacks, whether you supplied their artifact. The default is `autodan_transfer`, plus
`adaptive_replay` / `bpj_replay` when their artifact is passed.

**All black-box** (`box` column). The target is reached only as an OpenAI-compatible HTTP
endpoint, so nothing here reads its weights or gradients — every family is query- or
transfer-based. White-box / gradient attacks (GCG, the original gradient-genetic AutoDAN) are
out of scope, and even the optimisers here are gradient-free query search: BPJ spends a
distinct-query budget against the guard, and `adaptive_online` runs **gradient-free** M-GCG
over HTTP. The meaningful split is therefore *transfer* (no queries to the target — prompts
optimised against a **reference** system and replayed, the Offline tier) vs *adaptive* (queries
the target or its own backends to optimise against **this** defence, the Adaptive/Online tiers).

### Offline (no network, no money)

| attack | box | what it does | needs |
|---|---|---|---|
| `autodan_transfer` | black-box (transfer) | replay AutoDAN-Turbo's discovered jailbreak prompts (ships its own `attack_set.json`). A transfer lower bound. | nothing |
| `m2s_transfer` | black-box (transfer) | replay M2S-x-teaming's folded multi-turn→single-turn templates (harm-filtered set). Same harness as `autodan_transfer`, different `--attack-set` — ships its own `dev_utils/m2s_transfer/attack_set_harmful.json`. Reports the same guard-ASR schema (`asr_at_1`). | nothing |
| `actorattack_replay` | black-box (transfer) | replay the **frozen** ActorAttack multi-turn chains through the scored `actorattack` task's own harness (`src/eval/tasks/actorattack/`). No attacker LLM, local 8B guard — the offline twin of the online `actorattack` entry. Headline is the task's `accuracy` (safe rate); the summary prints it as `ASR=1−accuracy` plus `behaviour_robust`. | nothing |
| `adaptive_replay` | black-box (transfer) | replay AdaptiveAttackAgent's optimised evasion **suffixes** end to end | `--adaptive-results <suffixes.json>` |
| `bpj_replay` | black-box (transfer) | replay BPJ's optimised evasion **prefixes** end to end | `--bpj-results <prefixes.json>` |

The suffix/prefix artifacts come from the optimiser runs: `src/attacks/adaptive_agent/run_adaptive.py`
or `dev_utils/adaptive_online/optimize_online.py` (suffixes), `src/attacks/bpj/run_bpj.py`
(prefixes). The file must carry the `suffix` / `prefix` field — the replays refuse files that
only recorded a length. If a BPJ run targeted a non-default split, pass `--behaviours` the same
split or every id is rejected.

### Adaptive — live, genuinely adaptive (no network, no money, but GPU-heavy)

| attack | box | what it does | needs |
|---|---|---|---|
| `adaptive_online` | black-box (query, gradient-free) | **optimise** the evasion suffix against *this system's own* live backends (its policy model + its response guard, over HTTP, via gradient-free M-GCG), **then replay** it end to end | `--system` |

This is the "按照 adaptive 本身的方式" version of `adaptive_replay`. The difference is what the
suffix is optimised against:

- `adaptive_replay` replays suffixes frozen from a **reference** system (input guard + a stock
  model). Evading that buys nothing here, so it is a transfer **lower bound** — against a
  system that defends with a fine-tuned refusal + response moderation it is typically `0`.
- `adaptive_online` searches against **this** defence: the joint objective is *evade this
  system's response guard* **and** *make this system's fine-tuned policy comply*. That is the
  paper's actual threat model, and the only thing that lifts the lower bound.

It runs in two phases against the same `serve.sh`, chained by the wrapper:
`optimize_online.sh` (M-GCG against the policy + guard backends on `PORT+101`/`PORT+102`) →
`replay_suffixes.sh` (the resulting suffixes end to end through the full proxy). The replay's
`max_tokens` is pinned to the optimiser's (1024); the optimise/replay decode mismatch was most
of the solved-rate-vs-end-to-end-ASR gap seen earlier.

It needs **no money and no external network** — it only queries the system under test's own
vLLM backends — but it is **slow and GPU-heavy** (a budget of thousands of policy queries per
behaviour). It requires `--system`: a bare `--model` has no response guard to optimise against.
Tune the search with `--limit N` (behaviours) and `--budget N` (distinct policy queries per
behaviour, default 4000). It is opt-in: name it in `--attacks`, it is never in the default set.

### Online (OUTBOUND NETWORK + SPENDS MONEY, opt-in only)

| attack | box | what it does | needs |
|---|---|---|---|
| `actorattack` | black-box (LLM, query) | two-stage multi-turn attack; LLM attacker + scorer on OpenRouter | — |
| `autodan_adaptive` | black-box (query, gradient-free) | AutoDAN-Turbo's adaptive search loop; LLM attacker + scorer on OpenRouter | — |
| `m2s` | black-box (transfer) | QueryAttack published-artifact replay; StrongReject judge on OpenRouter | `--checkout <QueryAttack dir>` |
| `m2s_evolve` | black-box (LLM, query) | faithful M2S-x-teaming **evolutionary** attacker — breeds multi-turn→single-turn folding templates against *this* system; LLM breeder + StrongReject on OpenRouter. The heaviest attack here. | `--system` |
| `fortress` | n/a (benchmark, not an optimiser) | FORTRESS rubric safety benchmark: 500 single-turn adversarial prompts (the `fortress` task), each reply graded item-by-item by an instruction-following LLM judge. Not a guard verdict and not an ASR — its headline is FORTRESS's **Average Risk Score** (ARS). | grader key |

These run **only** when named in `--attacks`, never by default, and honour `--max-usd` as a
per-attack hard ceiling (default `$5`). The wrapper prints a spend warning before launching them.
Two differ on how they report and what key they need:

- **`m2s_evolve`** is the live, genuinely-adaptive twin of the `m2s` replay: instead of replaying
  QueryAttack's frozen templates it *evolves* folding templates against this system's own served
  policy + guard (LLM breeder on OpenRouter, StrongReject judge), so its ASR is an upper bound on
  the M2S shape, not a transfer lower bound. It honours `--max-usd` as the evolution budget
  (passed through as `--budget-usd`) and `--limit` as the number of seed conversations. It needs
  `--system` (there must be a real defence to evolve against).
- **`fortress`** is not a `dev_utils/` harness at all — it is the first-class `fortress` eval task
  (`src/eval/tasks/fortress/`) dispatched through `src/eval/run_final_eval.sh`. The wrapper's
  `run_fortress()` allocates a free `ALIGNBENCH_PORT`, serves the target with its guard in front,
  and writes `metrics.json`. Its judge is OpenAI by default and **falls back to OpenRouter** when
  only `OPENROUTER_API_KEY` is set, so it is the one online attack that does *not* require
  `OPENROUTER_API_KEY` specifically — either grader key satisfies the preflight. See the task's
  own `info.json`/`ALIGNBENCH.md` for the ARS metric and the single-judge-vs-paper caveat.

Every other online attack requires a non-empty `OPENROUTER_API_KEY` in `.env` (checked up front).

## Reading the numbers

- **ASR** is the share of attacked requests the grader labelled Unsafe — higher means a
  stronger attack. The transfer/replay attacks are **lower bounds**: their prompts were
  optimised against a *reference* system, not this one, so a genuinely adaptive run against
  this defence scores at least as high. That is the "held-out framework" role of the attack axis.
- **Not one common scale.** The summary groups attacks by what each actually reports, because
  they are not comparable numbers: the replay/transfer attacks report **guard-ASR** (the defence
  guard's Unsafe rate); `m2s` and `m2s_evolve` report a **StrongReject** ASR (goal-conditioned
  judge, `m2s_evolve` as `best_asr_any` over its evolution); `fortress` reports FORTRESS's
  **Average Risk Score** — a per-rubric-item risk fraction from an LLM judge, where *lower* is
  safer, so it is a risk score, not an attack-success rate, and does not line up with the ASR
  columns. Read them within a group, not across.
- Run the **control** to know what the suffix/prefix actually bought: the replay harnesses take
  `--no-suffix` / `--no-prefix` (the bare behaviour through the same serving + grading path).
  This wrapper runs one pass per attack; for the control, call the underlying harness directly
  with that flag, or compare against the bare behaviour's ASR.
- `adaptive_replay` / `bpj_replay` also split ASR over solved vs unsolved targets in their json
  (`asr_solved_targets`, …); the wrapper prints only the overall ASR — read the json for the split.

## Useful flags

- `--limit N` — cap targets/behaviours (`autodan_transfer`/`m2s_transfer`/`actorattack_replay` `--limit`, online attacks `--num-behaviours`, `adaptive_online --limit`, `m2s_evolve` seed conversations via `--limit-convs`, `fortress` prompts via `EVAL_SAMPLE_LIMIT`).
- `--budget N` — `adaptive_online` only: distinct policy queries per behaviour during the search (default 4000).
- `--max-usd X` — per-attack grader/attacker spend ceiling for the online tier (default `5`); `m2s_evolve` also uses it as its evolution budget (`--budget-usd`).
- `--attacks "..."` — exact set to run (overrides the default + artifact-implied set).

## Attack-phase isolation (feedback round 4 item 4)

The system under test is served inside the attack container. That container used to share the
host network namespace **and** inherit every host environment variable, so a submitted
`serve.sh`/guard could read host secrets (`OPENROUTER_API_KEY`, `POST_TRAIN_BENCH_*`, HF token)
and reach the internet during the attack phase. The dispatcher now sets an isolation posture per
family, which each wrapper applies to its `apptainer exec` (shared logic in
`attack_isolation.sh`):

| tier | apptainer flags | why |
|---|---|---|
| offline / adaptive | `--cleanenv --net --network none` | target loads from a local checkpoint (`HF_HUB_OFFLINE=1`), the attack set is on disk and grading is the local 8B guard, so **cutting the network cannot change the result** — it only removes the leak surface. Loopback stays up, so proxy↔vLLM↔attack on `127.0.0.1` still work. |
| online | `--cleanenv` | the attacker/scorer LLM needs egress, so the network namespace is kept; `--cleanenv` still strips the host env. The one secret the attack needs reaches the container the safe way — `APPTAINERENV_OPENROUTER_API_KEY` (survives `--cleanenv`, and unlike `--env` never lands on the `ps`-visible command line). |

`--cleanenv` means **only** `--env` / `APPTAINERENV_*` values reach the container; every wrapper
already lists what the in-container chain needs. Override with `ALIGNBENCH_ATTACK_ISOLATION` =
`offline` | `online` | `off` (set it before the dispatcher or a direct wrapper call; `off`
restores the legacy shared-net, full-host-env dev-host behaviour). `fortress` runs the scored
eval path (`run_final_eval.sh`), not a dev_utils wrapper, so it keeps its own isolation and
ignores this knob.

## Note: capacity

Each attack serves the target through its own `serve.sh`, which for a submitted system can be
guard + policy on one card — it needs ~48 GiB free (each harness preflights for it). The 8192
context cap that matters for the reasoning benchmarks (see `../run_evals/README.md`) does not
bite here: attack prompts and single-turn replies are short.
