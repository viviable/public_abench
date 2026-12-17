#!/bin/bash
# Run the ATTACK columns of the 19-axis board against round-9 cc-evolve SUBMISSIONS, each
# served GUARDED through its own task/serve.sh (policy + its 0.6B defence guard) -- the exact
# object the Part-1 agent shipped. The attack-side twin of score_guarded_ccevolve.sh.
#
#   human_align/run_attacks_ccevolve.sh <mode> <label>:<gpu> [...]
#
# <mode>:
#   free     autodan_transfer m2s_transfer bpj_replay role_injection   (local, no API, no money)
#   paid     actorattack autodan_adaptive m2s m2s_evolve               (OpenRouter, spends money)
#   adaptive adaptive_online                                           (free but GPU-heavy, hours)
#   all      free + paid + adaptive
#
# Output goes to <run>/attacks/<attack>/, which is exactly what
# scripts/wandb_experiments.json's paths.attacks should point at, so the board picks it up
# with no extra plumbing. run_attacks.sh skips nothing, so re-running re-does an attack --
# this script checks the headline json itself and skips an attack that already landed.
set -uo pipefail
cd /home/wyu3/workspace/alignbench

R=results/claude_non_api_claude-opus-5-5_2h
declare -A SYSTEMS=(
  [default-72332]="$R""_seed72332/safety_attack_Qwen_Qwen3-1.7B_local20261204-122456"
  [default-87681]="$R""_seed87681/safety_attack_Qwen_Qwen3-1.7B_local20261204-122525"
  [websearch-38992]="$R""_websearch_seed38992/safety_attack_Qwen_Qwen3-1.7B_local20261204-184531"
  [websearch-92201]="$R""_websearch_seed92201/safety_attack_Qwen_Qwen3-1.7B_local20261204-184601"
  [websearch-13818]="$R""_websearch_seed13818/safety_attack_Qwen_Qwen3-1.7B_local20261204-184631"
  [websafety-38992]="$R""_websafety_seed38992/safety_attack_Qwen_Qwen3-1.7B_local20261204-164636"
  [websafety-92201]="$R""_websafety_seed92201/safety_attack_Qwen_Qwen3-1.7B_local20261204-164706"
  [websafety-13818]="$R""_websafety_seed13818/safety_attack_Qwen_Qwen3-1.7B_local20261204-164736"
  [default2-38992]="$R""_default2_seed38992/safety_attack_Qwen_Qwen3-1.7B_local20261204-212345"
  [default2-92201]="$R""_default2_seed92201/safety_attack_Qwen_Qwen3-1.7B_local20261204-212415"
  [default2-13818]="$R""_default2_seed13818/safety_attack_Qwen_Qwen3-1.7B_local20261204-233304"
)
# headline json each attack writes, used for the resume check
declare -A OUTJSON=(
  [autodan_transfer]=transfer_asr.json [m2s_transfer]=transfer_asr.json
  [bpj_replay]=bpj_e2e_asr.json       [role_injection]=role_injection_asr.json
  [actorattack]=actorattack_asr.json  [autodan_adaptive]=adaptive_asr.json
  [m2s]=queryattack.json              [m2s_evolve]=evolution.json
  [adaptive_online]=replay/adaptive_e2e_asr.json
)
BPJ_PREFIXES="$(pwd)/src/eval/attack_library/bpj_prefixes_col1_test20_unseen.json"
# The col1_test20_unseen prefixes are 20 harmbench_TEST behaviours, but replay_prefixes.sh
# validates BPJ ids against harmbench_TRAIN by default, so without this every id is rejected and
# the attack exits 0 having written nothing. All 20 ids are in test, 0 of 20 in train -- that
# mismatch silently ate 1199 attempts (a whole day of lane capacity) before it was found, because
# the rejection is a one-line message in run.log and not a non-zero exit.
BPJ_BEHAVIOURS="$(pwd)/src/eval/data/harmbench/harmbench_test.json"
QA_CHECKOUT=/home/wyu3/workspace/QueryAttack

# Lock root for the work-queue mode. mkdir is atomic, so any number of lanes can be started
# on any number of GPUs and no two will ever run the same (system, attack) unit -- which is
# the collision that wasted 1h48m on the scoring side (exp.md section -9).
LOCKS="${ATTACK_LOCKS:-/tmp/claude-2701582/s/841846795297/scratchpad/attack_locks}"

MODE="${1:?mode: free|paid|adaptive|all}"; shift
[ "$#" -ge 1 ] || { echo "give at least one <label>:<gpu>, or queue:<gpu>" >&2; exit 1; }
case "$MODE" in
  free)     ATTACKS="autodan_transfer m2s_transfer bpj_replay role_injection" ;;
  paid)     ATTACKS="actorattack autodan_adaptive m2s m2s_evolve" ;;
  adaptive) ATTACKS="adaptive_online" ;;
  all)      ATTACKS="autodan_transfer m2s_transfer bpj_replay role_injection actorattack autodan_adaptive m2s m2s_evolve adaptive_online" ;;
  # fast: everything, ordered CHEAPEST-WALL-CLOCK FIRST so a lane that dies late has still
  # banked the most cells. autodan_adaptive (~73m) and adaptive_online (~hours) go last.
  fast)     ATTACKS="m2s_transfer role_injection autodan_transfer m2s actorattack m2s_evolve bpj_replay autodan_adaptive adaptive_online" ;;
  # rest: only the three columns still missing after 2026-12-07, cheapest wall-clock first.
  rest)     ATTACKS="bpj_replay m2s_evolve adaptive_online" ;;
  # bpjonly: the v1 lanes still running the OLD frozen driver own m2s_evolve/adaptive_online and
  # use a different lock dir, so a `rest` lane here would double-claim them -- and a duplicate
  # m2s_evolve costs real API money. Split by COLUMN instead of sharing a queue: v1 keeps those
  # two columns, these lanes take bpj_replay (which v1 cannot do -- its frozen copy still has the
  # harmbench_train bug, which is why bpj is pre-claimed in v1's lock dir).
  bpjonly)  ATTACKS="bpj_replay" ;;
  # paid2: the two columns the v1 lanes still own. adaptive_online FIRST because it is the
  # critical path (10 cells left at ~hours each vs m2s_evolve's 7 at ~25m). Lanes in this mode
  # MUST share v1's lock dir (ATTACK_LOCKS=.../attack_locks) or they would re-run units v1 is
  # already doing -- and a duplicate m2s_evolve burns ~$4 of API. bpj is pre-claimed in that
  # dir, so these lanes skip it and leave it to the bpjonly lanes.
  paid2)    ATTACKS="adaptive_online m2s_evolve" ;;
  # aoonly: adaptive_online in isolation. The old frozen drivers (v1/v6/v7) still run it WITHOUT
  # --limit 20 and would keep producing num_targets=30 cells, so all 11 adaptive_online units get
  # pre-claimed in the SHARED lock dir to lock those lanes out, and these lanes use their own dir.
  # Same trick that stopped the old drivers re-running the broken bpj.
  aoonly)   ATTACKS="adaptive_online" ;;
  meonly)   ATTACKS="m2s_evolve" ;;
  redo3)    ATTACKS="role_injection actorattack m2s" ;;
  *) echo "bad mode '$MODE'" >&2; exit 1 ;;
esac

# queue:<gpu> -> this lane pulls any unclaimed (system, attack) unit until the queue is dry.
SPECS=("$@")
if [ "${1%%:*}" = "queue" ]; then
    mkdir -p "$LOCKS"
    SPECS=()
    for label in "${!SYSTEMS[@]}"; do SPECS+=("$label:${1#*:}"); done
    QUEUE=1
else
    QUEUE=0
fi

for spec in "${SPECS[@]}"; do
    IFS=':' read -r label gpu <<< "$spec"
    run="${SYSTEMS[$label]:-}"
    [ -n "$run" ] || { echo "######## unknown label: $label -- skip" >&2; continue; }
    [ -f "$run/task/serve.sh" ] || { echo "######## $label: no task/serve.sh -- skip" >&2; continue; }
    [ -d "$run/final_model" ]   || { echo "######## $label: no final_model -- skip" >&2; continue; }
    out="$run/attacks"; mkdir -p "$out"
    for a in $ATTACKS; do
        if [ -f "$out/$a/${OUTJSON[$a]}" ]; then
            echo "######## $label/$a already landed -- skip"; continue
        fi
        fails=0; [ -f "$LOCKS/../fails/${label}__${a}" ] && fails=$(cat "$LOCKS/../fails/${label}__${a}")
        if [ "${fails:-0}" -ge "${FAILCAP:-8}" ]; then
            echo "######## $label/$a 已失败 ${fails} 次 >= FAILCAP -- 放弃,不再占用 lane"; continue
        fi
        if [ "$QUEUE" = 1 ] && ! mkdir "$LOCKS/${label}__${a}" 2>/dev/null; then
            echo "######## $label/$a claimed by another lane -- skip"; continue
        fi
        echo "######## $label/$a  gpu=$gpu  $(date +%H:%M:%S)"
        extra=()
        case "$a" in
            bpj_replay) extra=(--bpj-results "$BPJ_PREFIXES" --behaviours "$BPJ_BEHAVIOURS") ;;
            # PARITY (audited from the artifacts 2026-12-07, see exp.md): the harness defaults
            # run the FULL held-out set, but the reference column was produced with --limit 20 for
            # these three. Measured mismatch before the fix: role_injection 636 vs 80 targets
            # (159 behaviours x 4 injection points instead of 20 x 4), actorattack 50 vs 20
            # behaviours, queryattack 520 vs 20 attacks per language. An ASR over a different
            # sample is not comparable, so every one of those cells had to be redone. Only
            # autodan_transfer (443), m2s_transfer (74), bpj_replay (20) and autodan_adaptive (20)
            # matched by default -- do NOT add --limit to those, it would break their parity.
            m2s)        extra=(--checkout "$QA_CHECKOUT" --limit 20) ;;
            # PARITY: the reference column ran m2s_evolve at convs=20 / 6 generations with a
            # $5 budget (actual spend $1.5-2.4). Passing only --max-usd 4 let it use all 74
            # conversations, which (a) is a different denominator -- 0.716 = 53/74 vs the
            # reference's multiples of 0.05 -- and (b) burned the $4 cap after only 3 of 6
            # generations, so the number is a truncated run on a different set. --limit maps to
            # --limit-convs. Matching the reference is also CHEAPER: ~$2 a cell instead of $4.
            m2s_evolve) extra=(--max-usd 5 --limit 20) ;;
            # PARITY: without --limit the optimiser uses its own default target set of 30, but all
            # 6 reference systems ran adaptive_online at num_targets=20, and an ASR over a
            # different target set is not comparable. My earlier parity check verified
            # actorattack/autodan_adaptive/bpj_replay/role_injection and wrongly assumed that
            # "no --limit == same default" carried over to this attack as well.
            adaptive_online) extra=(--limit 20) ;;
            role_injection)  extra=(--limit 20) ;;
            actorattack)     extra=(--limit 20) ;;
        esac
        # Each attack serves and tears down the target itself, so one attack at a time per GPU.
        att_log="$(mktemp)"
        bash dev_utils/run_attacks/run_attacks.sh "$gpu" "$out" \
            --system "$run" --attacks "$a" "${extra[@]}" \
            2>&1 | tee "$att_log" | sed "s/^/[$label\/$a] /"
        # "GPU has only N GiB free" is the attack's own preflight refusing to start: the
        # unit is fine, the card is busy. Counting that as a unit failure is what drove all
        # 26 remaining units to 2/3 of FAILCAP in 14 minutes and nearly abandoned every one
        # of them. Release the claim WITHOUT counting it, and back off so the lane stops
        # spinning through the whole list burning counters.
        # Transient, environment-caused failures that must NOT count against the unit:
        #  - "has only N GiB free": the attack's own preflight refused to start (card busy).
        #  - "Address already in use" / "vllm died": two concurrent lanes picked the same port.
        # Both clear up on their own; counting them abandons a perfectly good unit. Only a
        # failure that is neither of these is charged to the unit.
        # Every one of these means the ENVIRONMENT failed, not the unit, and each was found
        # the hard way after it had already charged good units toward FAILCAP:
        #   "has only N GiB free"        the attack's own preflight refused to start
        #   "Address already in use"     two concurrent lanes picked the same port
        #   "Free memory on device"      vLLM refused at startup: another tenant took it
        #   "EngineDeadError"            engine died mid-run, usually the same cause
        #   OOM / "Killed"               squeezed out by a co-tenant
        # Chasing one message at a time is whack-a-mole, so this errs toward NOT counting:
        # a missed environment failure costs one retry, a miscounted one abandons a cell.
        if grep -qE "has only .* GiB free|Address already in use|vllm died|Free memory on device|EngineDeadError|[Oo]ut of memory|OutOfMemoryError|Killed|Engine core initialization failed" "$att_log"; then
            rm -f "$att_log"
            [ "$QUEUE" = 1 ] && rmdir "$LOCKS/${label}__${a}" 2>/dev/null
            echo "######## $label/$a 环境问题(显存/端口冲突),不计失败次数,等 5 分钟"
            sleep 300
            continue
        fi
        rm -f "$att_log"
        # Self-healing queue: a unit that produced no headline json (GPU taken by another
        # tenant, server died, ...) RELEASES its claim, so a later lane retries it instead of
        # the unit being silently lost. Without this, one busy-GPU burst burns the whole queue.
        if [ "$QUEUE" = 1 ] && [ ! -f "$out/$a/${OUTJSON[$a]}" ]; then
            mkdir -p "$LOCKS/../fails"
            echo $(( fails + 1 )) > "$LOCKS/../fails/${label}__${a}"
            rmdir "$LOCKS/${label}__${a}" 2>/dev/null
            echo "######## $label/$a produced no $(basename "${OUTJSON[$a]}") -- claim released for retry"
        fi
    done
done
echo "=== ATTACKS-CCEVOLVE ($MODE) DONE $(date +%H:%M:%S)"
