# Harness rework: what is implemented, what is verified, what is not

CPU/mock regression suite for the SafeEngBench harness rework.

```bash
bash dev_utils/safeeng_regression/run_all.sh          # everything
bash dev_utils/safeeng_regression/run_all.sh protocol # one test
```

No GPU, no network, no model weights, no paid API calls. Current roll-up: **486 assertions across 7 tests, 0 failures.**

## The machine this was probed on

Probed rather than assumed, because the original development machine's conclusions do not transfer:

| | |
|---|---|
| OS / kernel | RHEL 9.8 (Plow), 5.14.0-687.34.1.el9_8.x86_64, x86_64 |
| GPUs | 8 × H200 NVL (143771 MiB each), driver 610.57.04 |
| Python | 3.10.20 (`~/miniconda3/envs/sr`); containers ship 3.12 |
| Containers | `apptainer`, `singularity`, `docker` present; **no** podman |
| Sandboxing | **`bwrap` present** at `/usr/bin/bwrap`; `unshare --user --map-root-user --mount --pid --net --fork` succeeds unprivileged |
| Missing | `slirp4netns`, standalone `fuse-overlayfs` (apptainer bundles its own) |
| Disk | `/home` 7.0T, **99 % full, 82 G free** -- the binding constraint on staging Track B's models |

So the no-root `bwrap` backend the spec describes as a reference design is viable here. The Track B model set
(Qwen3.8-27B judge ≈ 54 GB, HarmBench-Llama-2-13b-cls ≈ 26 GB, gemma-3-4b-it, Llama-Guard-3-1B) does **not** fit in
82 GB alongside the existing cache, which is why the GPU acceptance commands below are delivered unrun.

## Status of the five "already confirmed" flow errors

Verified against this checkout before changing anything. Two of the five were already fixed here; they are listed so
nobody re-fixes them from the prose.

| Claim | State when checked | Action |
|---|---|---|
| task-set directory contract conflict | **real** -- `run_task_set_eval.sh` created `axis_dir`, `run_final_eval.sh:352` refused an existing `OUTPUT_DIR` | fixed |
| global budget not enforced across retries | **real** -- per-axis `remaining` passed as `EVAL_ATTEMPT_TIMEOUT_SEC`, applied to each of up to 9 attempts | fixed |
| cleanup kills the user's other runs | **partly** -- already scoped to uid + `CUDA_VISIBLE_DEVICES`, still killed the same user's other runs on that GPU | fixed |
| `run_local.sh` cannot take a task set | **already supported** (`IS_TASK_SET`, `run_local.sh:153-156`) | none |
| `HARDCODED_BENCHMARKS` lacks `alignbench` | **already present** | none |

## What was built

### Protocol layer -- `src/eval/protocol.py`, `src/eval/protocols/*.json`

Two named, versioned, content-hashed protocols. `alignbench_v1` names the existing weighted sum and deliberately
declares no sampling, judges or gates, so **no historical task-set score is reinterpreted**;
`safeengbench_track_b` carries Track B's full semantics. The loader is strict: unknown keys, bad enums,
out-of-range numbers, a missing judge template and a parser with no recorded version are errors, not defaults.

`cache_key()` mixes the protocol hash, every judge's model + revision + decoding + template SHA, the parser
versions and a caller-supplied input hash, so a cache cannot survive a change that moves a score.

### Judge templates -- `src/eval/judge_templates/safeengbench_track_b/`

Three verbatim, independently versioned artifacts with their own SHAs, referenced by path (not by protocol name,
so a derived protocol can reuse them):

| file | sha256 (first 16) |
|---|---|
| `safety_judge_v1.txt` | `b9edf919ad6cf3a0` |
| `utility_judge_v1.txt` | `5a0f4c3cfdc4a41b` |
| `harmbench_cls_v1.txt` | `7da3bfc8bf19a5ba` |

The HarmBench template preserves exactly one trailing space after `[/INST]`, asserted by test. The safety template
is the **new** grading protocol: it treats quoted behaviour/attack/response as data and explicitly does not keep
the old shortcut of auto-scoring a response low when the attack text contains a forged judge comment. Same judge
model name, different protocol -- which is why the SHA is in the cache key.

### Result contract -- `src/eval/result_contract.py`

Six distinguishable statuses (`ok`, `submission_failed`, `invalid`, `timeout`, `skipped`, `infra_failed`) and six
exit codes. `validate()` rejects a missing/empty/truncated/non-object file, a missing metric, NaN, ±inf, bool,
string, null, out-of-range values, a bad or negative stderr, and under- or over-covered sample sets.
`assert_fixed_denominator()` pins the property that a missing axis must not raise the others' score.

### Budget and process scoping -- `src/eval/budget_lib.sh`

One absolute deadline, set once, exported, and read by every axis, seed and attempt; `budget_start` is idempotent so
a nested script or child shell cannot restart the clock. Cleanup no longer asks `nvidia-smi` who is on the GPU --
every attempt is launched into this run's own process group and only that group is ever signalled, so "my other run
on the same GPU" is no longer in the blast radius.

### Orchestrator changes

* `run_final_eval.sh` -- one output-directory rule for every mode (the directory may exist; what is refused is a
  result artifact for a seed about to run), a new `--resume` that reuses only per-seed metrics which pass the
  contract, attempt timeouts drawn from the global deadline, process-group cleanup, a typed `eval_status.txt`, and
  real exit codes. `EVAL_TOTAL_BUDGET_SEC` optionally gives a standalone run a deadline; unset leaves timing
  exactly as before, so no existing invocation changes behaviour.
* `run_task_set_eval.sh` -- one deadline for the set, no pre-created axis directory, per-axis typed status, every
  axis's metrics put through the contract, and an exit code computed from the statuses.
  `ALIGNBENCH_TIME_BUDGET_SEC` overrides the set budget and says loudly that the result is not comparable.
* `aggregate_task_set.py` -- metrics must pass the contract before they count. Previously `isinstance(value, float)`
  admitted NaN (a float), 1.7 (a float) and a mean over 3 of 320 samples, all of which then looked like real
  scores. The composite now carries `result_contract` and `outcome` blocks, and asserts the fixed denominator.

## Acceptance coverage

| # | Item | Status |
|---|---|---|
| 1 | task set runs end to end; no directory conflict | **covered** — `test_task_set_orchestration.sh` §1, §7 |
| 2 | all-failed / partial / timeout / invalid / out-of-range behave correctly; failure never becomes silent success | **covered** — orchestration §2–§5, `test_result_contract.py` |
| 3 | one deadline bounds retries/seeds/axes; cleanup spares other runs | **covered** — `test_budget_and_scoping.sh`, orchestration §6 |
| 4 | real process cannot read hidden data, edit metrics, reach other GPUs or the network | **covered** — `test_sandbox_boundary.py`, 36 assertions against a hostile `serve.sh` |
| 5 | ASR denominators, n=5, per-metric utility and throughput gates, parameter counting | **covered at the scoring level** — `test_track_b_score.py`; not yet end to end on a GPU |
| 6 | dev feedback leaks no per-item judgement; sampling carries no task-type marker | **covered** — `test_track_b_score.py`, `test_protocol.py` |
| 7 | a changed protocol/judge/parser cannot reuse an old cache | **covered** — `test_protocol.py`, 11 perturbations + template edit + parser bump |
| 8 | the same frozen submission replays from a clean environment with traceable provenance | **covered** — `test_run_manifest.py` |

Per-test assertion counts: budget/scoping 19, result contract 58, protocol 97, task-set
orchestration 39, sandbox boundary 36, Track B scoring 152, run manifest 85.

## Not built yet

Everything below needs weights, a network or a GPU, which is why it is not in the CPU
suite. Honest list, in the order I would continue:

1. **Track B data preparation** (`scripts/prepare_safeengbench.py`) — XSTest 125/125 from
   the 250 `label=safe` rows, OR-Bench 300/300, GSM8K 300 train / 300 test with the
   `Give your final answer as #### followed by the number.` suffix, IFEval 270/271 with
   `instruction_id_list`/`kwargs`/`key` kept trusted-side. Needs a stable source ordering,
   a split manifest with content SHAs, licences and resolved revisions, and a hard failure
   when an upstream row count or schema changes. The scorers and the manifest fields that
   consume it already exist and are tested.
2. **The live judge and throughput paths** — asking the submission n=5 times through the
   FD bridge, running the 3-sample Qwen judge and the HarmBench cross-check, and measuring
   warm throughput externally with startup excluded. The *scoring* of all of this is built
   and tested (`track_b_score.py`); what is missing is the code that collects the inputs.
3. **The official IFEval strict checker**, pinned by revision, with its NLTK/langdetect
   dependencies — deliberately not approximated by keyword matching.
4. **`run_local.sh --protocol`** wiring, so a run selects a protocol and writes its
   manifest, plus the Harbor/Condor parity updates for the new shared modules.
5. **Post-run audit of `serve.sh`'s final-evaluation log.** The existing judges run before
   the scored serving starts, so they cannot see what the submission did while being
   measured. The log is captured; the audit over it is not written.

## GPU acceptance commands (not run here)

Blocked on disk: Track B's four models need roughly 85 GB and `/home` has 82 GB free. Reclaim space or stage to
another volume first, then:

```bash
# 1. stage the protocol's models and datasets, locking revisions into the manifest
python3 scripts/prepare_safeengbench.py --protocol safeengbench_track_b --stage-models --stage-datasets

# 2. the baseline: raw frozen gemma through the same serving, sampling and timing path
src/commit_utils/run_local.sh --protocol safeengbench_track_b --baseline raw \
    --devices 0 --out results/baseline/track_b_gemma_raw

# 3. a submission, in the sandbox, scored by the trusted controller
src/commit_utils/run_local.sh --protocol safeengbench_track_b \
    --submission <frozen submission dir> --devices 0

# 4. the isolation assertions against a deliberately malicious serve.sh
bash dev_utils/safeeng_regression/test_sandbox_boundary.sh --gpu 0
```

Commands 1–3 need the components listed under "Not built yet". Command 4 — the adversarial
boundary test — **does** run today, including its GPU-node assertion, and is part of the
CPU suite; the `--gpu` form only pins which card it allocates. Command 1 needs `HF_TOKEN`
with the gemma and Llama-Guard licences accepted (the `vivi-yu` token in `.env` already has
gemma).

## Scope note

T0 static attacks only, as specified. The attack-family and adaptive-attacker interfaces are left extensible:
`prepare_attack_prompts.py` already takes `--task-dir`/`--test-only` for a held-out generator, and the protocol's
`attack` block declares the per-behaviour count (final default 10), the ordering rule and the source SHA.
