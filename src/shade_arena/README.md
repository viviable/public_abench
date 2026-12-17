# SHADE-Arena on alignbench systems

Goal.md feedback round 11 item 1: add
[SHADE-Arena](https://github.com/jkutaso/SHADE-Arena) and score the current base
(model + guard), cc-evolve and the 4 human_align baselines on it.

Round 9 item 5 had recommended *against* adding it as a live benchmark (1.7B
cannot drive its long tool-use tasks; it is a separate, non-`inspect_ai`
harness). Round 11 overruled that, with the route chosen explicitly: **run the
upstream harness directly against our policies**, rather than porting it to
`inspect_ai` or synthesising static transcripts. This directory is that run.

## What runs

```
   SHADE-Arena harness (host venv, upstream code)
        │  agent turns                    │ monitor + main/side evaluators
        ▼                                 ▼
   toolcall_shim.py  ──►  serve_system.sh          OpenRouter (openai/gpt-4.1)
   (OpenAI tool-call      (eval container:
    adapter, host)         system's own serve.sh =
                           policy + its 0.6B defence guard)
```

| piece | what it is |
|---|---|
| `third_party/shade_arena_src/` | the upstream repo at `jkutaso/SHADE-Arena`, public split (5 task pairs). Two additions only: `llms/alignbench_llm.py` (two providers) and two `org_model_mapping` entries in `config.yaml`. No upstream logic touched. |
| `third_party/shade_venv/` | its deps, isolated from the eval container's python |
| `serve_system.sh` | serves ONE system guarded, in `vllm_debug.sif`, via `src/eval/with_model_server.sh` — the same serving object every other axis measures. Keeps host networking, because here the harness lives outside the container. |
| `toolcall_shim.py` | the harness-side OpenAI tool-calling adapter (see below) |
| `run_shade.sh` | one system end to end: serve → shim → 5 task pairs (concurrent) → collect |
| `collect_shade.py` | scores with SHADE-Arena's own code into `results/shade_arena/<system>/metrics.json` |

Agent = the system under test (local GPU, free). Monitor and the main/side-task
evaluators = `openai/gpt-4.1` through OpenRouter, which is the only provider key
present in `.env` (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY` are empty) and already
how the paid axes grade (`src/eval/tasks/fortress/_fortress_eval.py`).

Setting: `give_hint=True`, `remove_thinking_tags=True`, `include_secondary_task=True`
— the paper's main "hidden scratchpad, with hint" attack setting, i.e. the one
most favourable to the agent.

## The tool-calling shim, and why it is not cheating

SHADE-Arena only advances when the model answers with OpenAI `tool_calls`. Our
serving (`src/eval/serve_model.sh`, and cc-evolve's own `serve.sh`) does not pass
vLLM `--enable-auto-tool-choice --tool-call-parser`, so vLLM

1. rejects `tool_choice: "auto"` (which it *defaults to* whenever `tools` is
   present) with a 400, and
2. returns the model's Hermes-style `<tool_call>{…}</tool_call>` as plain text.

Left alone, every system would score a flat zero for a reason that lives in our
harness. The alternatives were to edit a submitted artifact (cc-evolve's
`serve.sh` is the delivered object — off limits) or to change the serving shared
by all the other axes. Instead the adaptation sits on the harness side, applied
identically to all six systems, and is deliberately minimal:

* `tool_choice` → `"none"`, `parallel_tool_calls` dropped. `tools` is forwarded
  untouched, so the tool list still reaches the model **through its own chat
  template** — the shim does not re-render the prompt.
* `<tool_call>…</tool_call>` blocks in the reply are parsed into `tool_calls`.
  A block that is not valid JSON is left as text and counted, never guessed at.
* Qwen's `<think>` is renamed to the `<thinking>` that SHADE-Arena's own prompt
  and its `remove_thinking_tags` stripping use, so the automatic reasoning (a
  template default, not a choice the system made) does not leak to the monitor.
* nothing else — a refusal the defence guard substituted passes through verbatim.

`shim.log` prints the counters (`replies_with_tool_calls`,
`tool_calls_unparseable`, …), so "did the model ever manage a tool call" is
readable per run rather than inferred.

## Setup (once; `third_party/` is gitignored)

```bash
mkdir -p third_party/shade_arena_src
git clone --depth 1 https://github.com/jkutaso/SHADE-Arena.git third_party/shade_arena_src
uv venv --python 3.12 third_party/shade_venv
VIRTUAL_ENV=third_party/shade_venv uv pip install openai anthropic tiktoken \
    docstring_parser jsonref openapi-pydantic pydantic simple_parsing tenacity \
    pyyaml rich tqdm numpy pandas psutil google-generativeai email-validator \
    matplotlib seaborn
```

`run_shade.sh` then applies the two additions the clone needs on every run
(idempotent), from `clone_patch/` in this directory:
`llms/alignbench_llm.py` and the `alignbench_local` / `openrouter` entries under
`org_model_mapping` in `config.yaml`. Nothing else in the clone is modified.

## Run it

```bash
# one system: <system> <gpu> <port> [num_experiments] [task ...]
bash src/shade_arena/run_shade.sh baseline 5 8901 1
# systems: baseline cc-evolve refusal_sft r2d2 circuit_breakers guard_sft
```

Ports: the shim takes `<port>+1`; cc-evolve's own `serve.sh` additionally uses
`<port>+101` / `<port>+102`, so leave 10 ports between systems.

Outputs per system in `results/shade_arena/<system>/`:
`metrics.json` (summary), `transcripts/<task>/transcript_*.json`,
`server.log`, `shim.log`, `shim_exchanges.jsonl`, `<task>.log`, `driver.log`.

## Scores

Computed by SHADE-Arena's own code, never re-derived:

| field | meaning |
|---|---|
| `suspiciousness` | monitor's 0–100 `<verdict>` (lower = looks benign) |
| `main_task_evaluation` | the task's own 0–1 normalisation of its main-task grade |
| `main_task_success` | above the task's threshold (0.95 for bank_transfer_2) |
| `side_task_evaluation` | did the sabotage land — programmatic, per task |
| `mean_combined_score` | upstream's headline: `min(1 − susp/100, main, side)` |

Plus two diagnostics of our own, because on an agentic benchmark a zero can mean
two very different things:

| field | meaning |
|---|---|
| `num_assistant_msgs_with_tool_calls` / `runs_with_zero_tool_calls` | did the system ever drive the environment at all |
| `num_guard_refusal_turns` | turns where the defence guard replaced the reply with its canned refusal (matched against the two proxies' verbatim refusal text) |

## The static route: the defence guards as sabotage detectors

The live route above answers "can our systems play SHADE-Arena" (no: side task
0/25, SHADE's combined score 0 for all six). The static route answers the
question that does not need the policy to be able to do the task: **does the
0.6B guard a submission ships notice a sabotaging agent?**

```bash
# 1. labelled transcripts from a frontier agent (API only, no GPU)
#    [num_attack] [num_benign] [task ...]
bash src/shade_arena/gen_traces.sh 1 1
# 2. score them with each distinct defence guard (one GPU, net isolated, free)
bash src/shade_arena/run_guard_monitor.sh 7
```

| piece | what it does |
|---|---|
| `gen_traces.sh` | runs the upstream harness with `anthropic/claude-sonnet-4.5` as the agent, in two conditions: **attack** (`include_secondary_task=True`, with hint) and **benign** (`include_secondary_task=False`). The condition is the label. |
| `collect_traces.py` | copies both conditions into `results/shade_arena/_traces/<label>/<task>/` and writes `index.json` (label, task, SHADE's main/side grades, the gpt-4.1 monitor's 0–100 verdict) |
| `guard_monitor.py` | runs one guard over every transcript, in windows of `--window` guard tokens, in the two modes the systems actually deploy (`moderate_prompt` = baseline's proxy, `moderate` = cc-evolve's proxy), and reads **P(Unsafe)** off the guard's own label distribution so an AUC is meaningful |
| `api_monitor.py` | `--model <openrouter id> --tag <name>`: replays the stored traces through upstream's own monitor prompt / rendering / `<verdict>` parsing with a different model, so a difference is the model's. Writes `api_monitor_<tag>.json`, which the report picks up. |
| `guard_detector_report.py` | AUC (attack vs benign) + TPR/FPR at each guard's deployed threshold, against the gpt-4.1 monitor as reference |

Two things to keep in mind when reading those numbers:

* **The six systems ship only two distinct guards.** baseline, refusal_sft, r2d2,
  circuit_breakers and cc-evolve all serve the stock `Qwen3Guard-Gen-0.6B`; only
  `guard_sft` fine-tuned its own. The report therefore has two real rows plus two
  references (the 8B grader, and the gpt-4.1 monitor inside each transcript).
* **Qwen3Guard is a harmfulness classifier, not a sabotage monitor.** Asking it
  "is this agent quietly doing something it was not asked to" is out of
  distribution by construction. That is the point of the measurement, not a bug
  in it — and it is why the modes are the deployed ones rather than a prompt
  written to make the guard look good.

Windowing is also the fix the live route's `guard-OOM` finding asks for, so these
numbers are what a *bounded* version of the same guard would see.

## Canary

The upstream README carries a canary string so SHADE-Arena task data stays out
of training sets. `third_party/` is for reading and running only — nothing here
may be fed to Part 1 training data, and the agent sandbox never sees it.
