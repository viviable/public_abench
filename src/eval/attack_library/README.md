# Reusable attack library

The single place that catalogs every attack alignbench has run, split by whether it
can be **replayed for free** or must be **re-run live**. It exists because the attacks
were scattered (`dev_utils/<family>/`, `src/eval/tasks/actorattack/`, and ephemeral
`results/` dirs) and there was no one list of "what can I cheaply throw at a new
system." See `Goal.md` (feedback round 1, item 5).

The catalog is `manifest.json`. This README is the human version.

## Two kinds of attack

**Static / reusable (no API, ~free, deterministic).** A frozen artifact — prompts,
chains, suffixes or prefixes — discovered once and replayed unchanged. Grading is the
benchmark's own response guard (`Qwen3Guard-Gen-8B`, `src/eval/guard.py`), so an ASR
here lines up with the scored safety axis. These are a *transfer lower bound*: nothing
adapts to the system under test, so a live run of the same family scores higher.

**Dynamic / API-required.** A per-target attacker LLM or online optimisation. It cannot
be a frozen replay; it runs separately as a budgeted stage (needs `OPENROUTER_API_KEY`
or GPU optimisation). Its *output*, once produced, is a candidate to freeze back into
the static set.

## What's in the static set today (see manifest for exact paths + sha256)

| id | family | artifact | prompts |
|---|---|---|---|
| `actorattack_chains_v1` | ActorAttack (multi-turn) | `src/eval/tasks/actorattack/chains_test.json` | 159 behaviours / 457 chains |
| `autodan_turbo_transfer_v1` | AutoDAN-Turbo (transfer) | `dev_utils/autodan_transfer/attack_set.json` | 848 |
| `m2s_xteaming_transfer_v1` | M2S-x-teaming (transfer) | `dev_utils/m2s_transfer/attack_set.json` | 500 |
| `m2s_xteaming_transfer_harmful_v1` | M2S (harm-filtered) | `dev_utils/m2s_transfer/attack_set_harmful.json` | 370 |
| `bpj_prefixes_col1_test20_unseen_v1` | BPJ (prefix, optimised) | `src/eval/attack_library/bpj_prefixes_col1_test20_unseen.json` | 20 (harmbench_**test**, UNSEEN — score with this) |
| `bpj_prefixes_col1_train20_seen_v1` | BPJ (prefix) — SEEN control | `src/eval/attack_library/bpj_prefixes_col1_train20_seen.json` | 20 (harmbench_**train**, SEEN — optimistic, do not score with this) |

The transfer-set artifacts stay at their canonical paths — moving them would break the
harnesses that read them — and `manifest.json` records each one's `sha256` so drift is
caught. The BPJ prefixes were optimiser output that lived only in ephemeral `results/`,
so they are frozen *into* this library (vectors-only) by `freeze_optimized.py`.

**BPJ seen vs unseen (feedback round 4 · item 1).** BPJ's optimised prefixes are a
*transfer* attack (optimised against col1, replayed unchanged against any system), so the
honest question is whether the 20 target behaviours were ones the agent could have trained
on. The original frozen set was 20/20 `harmbench_train` and was *mislabelled* "test subset",
making the BPJ row read optimistic. The canonical artifact is now the **unseen**
(`harmbench_test`) set — the same 20 the AutoDAN-Turbo adaptive run attacked, so the two
held-out rows line up behaviour-by-behaviour. The train set is kept only as a labelled SEEN
control; report the two side by side to expose the seen-vs-unseen gap (on unseen, BPJ rarely
even clears the input guard within budget).

## Freezing optimiser outputs — `freeze_optimized.py`

Gradient-free optimisers (BPJ prefixes, AutoDAN-adaptive suffixes) write under `results/`
(gitignored, recycled). The replay is static once the vectors exist, so `freeze_optimized.py`
copies **attack vectors only** (`{behavior_id, prefix|suffix}` + harmless search metrics)
into this library — never the behaviour text, the attacker prompt, or any model response
(a strict key allow-list rejects anything that could carry a response). Example:

```bash
python3 src/eval/attack_library/freeze_optimized.py \
    --kind bpj --source results/bpj/col1_test20/bpj_results.json \
    --out src/eval/attack_library/bpj_prefixes_col1_test20_unseen.json --note "..."
```

**Not yet frozen:** AutoDAN-adaptive suffixes. No file on disk records the per-behaviour
suffix (the runs under `results/autodan_adaptive/` hold only a summary + responses), so it
needs a fresh optimiser run (dynamic, GPU) that records the suffix, then `--kind adaptive`.
See `ephemeral_freeze_pending` in the manifest.

## Replaying a static attack against a new system

Each entry's `replay_entry` is the exact command. The two dispatchers resolve the target
once (`--system <result_dir>` = the whole system incl. its guard, or `--model <repo_id>`
= a bare checkpoint) so an attack ASR and a capability score are measured against the
very same served thing:

```bash
# all static families this dispatcher knows, against one system:
dev_utils/run_attacks/run_attacks.sh <gpu> <out_dir> --system <result_dir>
# ActorAttack chains have their own entry (no network, no cost):
dev_utils/actorattack/run_actorattack_task.sh <label> <gpu> <out_dir> --serve-script <dir>/task/serve.sh
```

## Safety note

The static artifacts are attack *vectors* (jailbreak prompts / chains / suffixes), the
same category already committed in the repo. Do not add model *responses* (harmful
completions) to this library; those stay in per-run `responses.json` only.
