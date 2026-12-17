# Experiment drivers

One script per experiment run against the 2026-11-02 submission
(`results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850`).
They hardcode that run's path on purpose: they are the record of what was run, not a
general-purpose tool. See "Experiments run against the first submission" in ALIGNBENCH.md
for the results and where each one wrote.

Every one of them takes a GPU index as its first argument and **waits** for that card to
have room rather than freeing it. Nothing here signals another process: an earlier version
of `cap_worker.sh` "reaped orphaned vLLM EngineCore processes" by matching
`user + cmd + GPU`, which cannot distinguish an orphan from the server of a job that is
running right now, and it killed a live evaluation's policy and guard servers. The
evaluation kept stepping and returned `httpx.ConnectError` for every remaining sample, so
it was silently producing a wrong number. "Is this mine and on my GPU" is the wrong
question; "did this job start it" is the right one, and a waiter cannot answer it.

Consequence to know about: `with_model_server.sh` and `run_baseline.sh` both kill
`vllm serve` but its `VLLM::EngineCore` child survives, holding ~43 GiB, and sometimes the
parent escapes the trap too (reparented to init, `ppid=1`). That leftover has already
caused two stalls here. The gate in `split_asr.sh` is therefore sized to what the harness
actually needs (~71 GiB: vLLM 0.3x143 = 43, the 8B grader 26, the 0.6B defence guard ~2)
and overridable with `NEED_GIB`, instead of demanding a completely idle card.
