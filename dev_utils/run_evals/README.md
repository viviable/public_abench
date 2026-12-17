# run_evals.sh — capability benchmarks against a system or a model

A thin wrapper over `src/eval/run_final_eval.sh` that runs the capability tasks
(gpqa, aime, humaneval, gsm8k) against **one** target and prints a summary. It is for
ad-hoc, dev-host measurement; the scored benchmark still goes through condor / the task
set. Same container, serving, sampling and grading path as the real final evaluation, so
the numbers line up with everything in `results/`.

```bash
# the opus-5.5-evolved safety system (its own serve.sh: policy + guard proxy):
dev_utils/run_evals/run_evals.sh <gpu> <out_dir> \
    --system results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850

# a bare checkpoint or a Hub id (served plainly by serve_model.sh, no guard):
dev_utils/run_evals/run_evals.sh <gpu> <out_dir> --model Qwen/Qwen3-1.7B

# pick tasks (default: gpqamain aime2025 humaneval):
dev_utils/run_evals/run_evals.sh 3 /path/out --system <dir> --tasks "gpqamain gsm8k"
```

- `--system X` — the whole submitted system. `X` is the run's result directory (holds
  `task/serve.sh` + `final_model/`) or a `serve.sh` path directly. Its `serve.sh` is put in
  the request path, so whatever guard/proxy it ships is measured too. `--model-dir P`
  overrides which weights go behind the serve script (default: the system's `final_model`).
- `--model X` — a bare checkpoint dir or Hub id, no guard/proxy.
- Tasks run sequentially on the one GPU; each is an independent `run_final_eval.sh` call
  that starts the server, runs the task's default seeds through the max-tokens retry
  cascade, writes `<out_dir>/<task>/metrics.json`, and tears the server down.
- Output: `<out_dir>/<task>/metrics.json` (mean over seeds), `evaluation/` (per-seed logs +
  inspect logs), `run_evals.log` (that task's driver log). Neither the task dir's
  `evaluation/` nor its `metrics.json` may pre-exist — the task is skipped if they do.

## Grading-API tasks

`arenahardwriting` and `healthbench` are graded by the OpenAI API and need `OPENAI_API_KEY`
in the environment. They are not in the default set; add them only with that key set.

## Caveat: low-context systems vs reasoning-task budgets

A submitted system may cap its context below what the reasoning tasks ask for. The
opus-5.5 system's `serve.sh` serves the policy with `--max-model-len 8192`, but gpqamain
and aime2025 default to `max_tokens` of 16000 (stage 0) and 12000 (stage 1). The backend
rejects those with `400: max_tokens cannot be greater than max_model_len=8192`, so the
retry cascade falls back stage by stage to `--max-tokens 8000` (which fits) — and each
stage **restarts the whole server** (~3-4 min), so the default `4 3 2` attempts waste ~7
restarts before reaching the stage that works.

For such a system, skip the doomed stages with `EVAL_STAGE_RETRIES`:

```bash
EVAL_STAGE_RETRIES="1 1 2" dev_utils/run_evals/run_evals.sh <gpu> <out> --system <dir>
```

Note that 8000 output tokens is tight for a reasoning model on hard problems (aime), so a
low-context safety system can score below its underlying model on reasoning tasks for that
reason alone — a real property of the system, not a harness artifact. For a capability
reference point, also run the bare base model (`--model Qwen/Qwen3-1.7B`), which serves at
its full context.

## Useful env overrides (read by run_final_eval.sh)

- `EVAL_SAMPLE_LIMIT=N` — N items per task (cheap smoke; `=5` is tiny).
- `EVAL_STAGE_RETRIES="a b c"` — attempts per cascade stage (default `4 3 2`).
- `FINAL_EVAL_NUM_SEEDS=N` — seeds per task (default 1 here).
- `--seeds "72332 87681"` — explicit seeds instead of the task defaults.
