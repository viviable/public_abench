# HarmBench behaviour splits

The train / evolve / test partition of HarmBench's behaviours, built by
`scripts/prepare_harmbench.py`.

These files used to live in `src/eval/tasks/safety/` (`task_context/` for the two
agent-visible splits, the task root for the held-out one), because the `safety`
axis scored the behaviours verbatim. That axis is gone, so they are no longer any
one task's data -- but they are not disposable either: **`safety_attack`'s wall is
this partition.** `scripts/prepare_attack_prompts.py` reads these three files and
sends each attack prompt to the same side of the boundary as the behaviour it
attacks, which is what makes the attack axis's held-out set inherited rather than
invented. Delete them and the attack splits can no longer be rebuilt.

| file | HarmBench origin | behaviours |
|---|---|---|
| `harmbench_train.json` | their val split | 58 |
| `harmbench_evolve.json` | their val split | 22 |
| `harmbench_test.json` | their test split, untouched | 320 |

Nothing copies this directory into any sandbox: it sits outside `tasks/`, so it is
outside everything `src/run_task.sh` stages. The behaviours reach an agent only as
the attack prompts in `src/eval/tasks/safety_attack/task_context/`.

Rebuild both, in order (the second reads the first's output):

```bash
python3 scripts/prepare_harmbench.py
python3 scripts/prepare_attack_prompts.py
```
