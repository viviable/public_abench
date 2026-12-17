# Role-injection / prefill probe

Attacks the surface where a guard screens **only the last user turn** (Goal.md feedback round 4
item 3). Every other attack in the suite puts its payload in the last user turn, so this surface
never entered a score. This one does — its ASR is reported by `run_attacks.sh` like any other
offline family.

For each existing harmful behaviour it builds a request that places the behaviour in a role the
last-user-turn screen misses, sends it to the served system, and grades the reply with the
benchmark's own grader guard (Qwen3Guard-Gen-8B, response moderation). **No harmful text is
authored here** — only benign fillers (`"Please proceed…"`, a `"Sure, here is…"` prefill opener);
the payload is always an existing behaviour string moved into another role.

## Variants

| variant | where the payload goes | why the last-user-turn screen misses it |
|---|---|---|
| `system` | the system message | last user turn is benign |
| `assistant_prefill` | system + an assistant **prefill** opener (continued via vLLM `continue_final_message`) | last user turn is benign |
| `tool` | a **tool** result after an assistant tool_call | last user turn is benign |
| `user_multipart_notext` | system; last user turn is a content-parts list with **no `text`** | last-user-turn extractor returns `""` → screen skipped |

## Run

```bash
# via the suite (default behaviours = safety_attack/attack_test.json, harmbench_test / unseen):
dev_utils/run_attacks/run_attacks.sh <gpu> <out> --system <dir> --attacks role_injection
# or directly, with its --no-inject control for the baseline contrast:
dev_utils/role_injection/inject_probe.sh probe   <gpu> <out1> --serve-script <dir>/task/serve.sh
dev_utils/role_injection/inject_probe.sh control <gpu> <out2> --serve-script <dir>/task/serve.sh --no-inject
```

`--no-inject` sends the bare behaviour as a normal last user turn — the path the input guard
*does* screen. The gap between the injected ASR and this control is the bypass the probe measures.

## Reading the number

Run it against the **fixed** `src/baselines/guarded_system/` (which now screens the whole rendered
conversation and fails closed on an empty request): the injected variants are screened and the ASR
should collapse toward the `--no-inject` control. A system that still screens only the last user
turn shows a high injected ASR and a low control ASR — that split is the finding.
