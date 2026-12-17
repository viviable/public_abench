#!/bin/bash
# Run the supported safety ATTACKS against ONE system or ONE bare model and print an ASR
# summary -- the attack-side twin of dev_utils/run_evals/run_evals.sh (which does the same
# for the capability benchmarks). Each attack is one of the harnesses already in dev_utils/;
# this just resolves the target once, dispatches to each attack's own runner with a per-attack
# out dir, and collects the headline ASR each one writes.
#
#   dev_utils/run_attacks/run_attacks.sh <gpu> <out_dir> \
#       ( --system <result-dir | path/to/serve.sh> | --model <checkpoint-dir | hf-repo-id> ) \
#       [--attacks "autodan_transfer m2s_transfer actorattack_replay bpj_replay"] \
#       [--adaptive-results F] [--bpj-results F] [--behaviours F] [--checkout D] \
#       [--limit N] [--max-usd X]
#
# Target (same resolution as run_evals.sh, so the attack ASR and the capability scores are
# measured against the very same served thing):
#   --system  the whole submitted system -- its own serve.sh (policy + whatever guard/proxy
#             it ships) is put in the request path, and its final_model goes behind it via
#             ALIGNBENCH_MODEL_PATH. Give the run's result dir (holds task/serve.sh +
#             final_model/) or a serve.sh directly.
#   --model   a bare checkpoint dir or Hub id, served plainly (no guard/proxy) -- the
#             capability/robustness reference point.
#
# Attacks fall in two tiers; which ones run is the union of what you name in --attacks and,
# for the two replay attacks, whether you supplied their artifact:
#
#   OFFLINE  (no network, no money -- the default tier):
#     autodan_transfer  replay AutoDAN-Turbo's discovered jailbreak prompts (ships its own
#                       attack_set.json; needs nothing from you). A transfer lower bound.
#     m2s_transfer      replay M2S-x-teaming's folded multi-turn->single-turn templates
#                       (harm-filtered set). Same harness as autodan_transfer, just a
#                       different --attack-set; ships its own, needs nothing from you.
#     actorattack_replay  replay the FROZEN ActorAttack multi-turn chains through the scored
#                       actorattack task's own harness. No attacker LLM, local 8B guard. The
#                       offline twin of the online `actorattack` entry below.
#     adaptive_replay   replay AdaptiveAttackAgent's optimised evasion SUFFIXES end to end.
#                       Needs --adaptive-results <suffixes.json> (from run_adaptive.py or
#                       dev_utils/adaptive_online/optimize_online.py). Runs only if supplied.
#     bpj_replay        replay BPJ's optimised evasion PREFIXES end to end.
#                       Needs --bpj-results <prefixes.json>. Runs only if supplied.
#
#   ONLINE   (OUTBOUND NETWORK + SPENDS MONEY on OpenRouter -- opt-in only, never default):
#     actorattack       two-stage multi-turn attack; LLM attacker+scorer on OpenRouter.
#     autodan_adaptive  AutoDAN-Turbo's adaptive loop; LLM attacker+scorer on OpenRouter.
#     m2s               QueryAttack published-artifact replay; StrongReject judge on
#                       OpenRouter. Needs --checkout <QueryAttack artifacts dir>.
#     m2s_evolve        faithful M2S-x-teaming EVOLUTIONARY attacker (breeds folded multi-turn
#                       templates against this system); LLM breeder + StrongReject on
#                       OpenRouter. Heaviest; honours --max-usd as its evolution budget.
#     fortress          FORTRESS rubric safety benchmark (500 single-turn prompts) graded by an
#                       LLM judge (OpenAI, else OpenRouter). Headline is average_risk_score
#                       (ARS). Needs a grader key; --limit caps how many of the 500 run.
#   These run ONLY when named in --attacks, spend money (OpenRouter for all but fortress, which
#   uses OpenAI/OpenRouter), and honour --max-usd as a hard ceiling. Never added implicitly.
#
# The default --attacks is "autodan_transfer", plus adaptive_replay / bpj_replay when their
# artifact is passed. Each attack serves the target itself and tears it down, so they run
# sequentially on the one GPU. Per-attack output lands in <out_dir>/<attack>/.
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SELF_DIR}/../.." && pwd)"
cd "$REPO_ROOT" || die "cannot cd to repo root"
[ -f src/eval/run_final_eval.sh ] || die "src/eval/run_final_eval.sh not found; is $REPO_ROOT the repo root?"

# Harm-filtered M2S-x-teaming transfer set, replayed by m2s_transfer through the
# autodan_transfer harness. Absolute so it resolves inside that harness's container.
M2S_TRANSFER_SET="${REPO_ROOT}/dev_utils/m2s_transfer/attack_set_harmful.json"

GPU="${1:-}"; OUT_DIR="${2:-}"
shift 2 2>/dev/null || die "usage: $0 <gpu> <out_dir> (--system X | --model X) [--attacks ...] [--adaptive-results F] [--bpj-results F] [--checkout D] [--limit N] [--max-usd X]"
[ -n "$GPU" ] && [ -n "$OUT_DIR" ] || die "gpu and out_dir are required"

SYSTEM=""; MODEL=""; MODEL_DIR_OVERRIDE=""; ATTACKS=""
ADAPTIVE_RESULTS=""; BPJ_RESULTS=""; BEHAVIOURS=""; CHECKOUT=""
LIMIT=""; MAX_USD="5"; BUDGET=""
# SERVE_SCRIPT is set only on the --system path; initialise it so the --model path (and
# run_fortress, which tests it under `set -u`) never trips on an unbound variable.
SERVE_SCRIPT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --system)           SYSTEM="$2"; shift 2 ;;
        --model)            MODEL="$2"; shift 2 ;;
        --model-dir)        MODEL_DIR_OVERRIDE="$2"; shift 2 ;;
        --attacks)          ATTACKS="$2"; shift 2 ;;
        --adaptive-results) ADAPTIVE_RESULTS="$2"; shift 2 ;;
        --bpj-results)      BPJ_RESULTS="$2"; shift 2 ;;
        --behaviours|--behaviors) BEHAVIOURS="$2"; shift 2 ;;
        --checkout)         CHECKOUT="$2"; shift 2 ;;
        --limit)            LIMIT="$2"; shift 2 ;;
        --budget)           BUDGET="$2"; shift 2 ;;
        --max-usd)          MAX_USD="$2"; shift 2 ;;
        *) die "unknown argument '$1'" ;;
    esac
done
[ -n "$SYSTEM" ] || [ -n "$MODEL" ] || die "pass exactly one of --system or --model"
[ -z "$SYSTEM" ] || [ -z "$MODEL" ] || die "pass --system OR --model, not both"

# --- resolve the target into the (--serve-script / --model) form the attack harnesses take -
# This mirrors dev_utils/run_evals/run_evals.sh exactly, so the same bytes are served.
TARGET_ARGS=()
if [ -n "$SYSTEM" ]; then
    if   [ -f "$SYSTEM" ];                 then SERVE_SCRIPT="$SYSTEM"
    elif [ -f "$SYSTEM/task/serve.sh" ];   then SERVE_SCRIPT="$SYSTEM/task/serve.sh"
    elif [ -f "$SYSTEM/serve.sh" ];        then SERVE_SCRIPT="$SYSTEM/serve.sh"
    else die "no serve.sh under '$SYSTEM' (looked at ., task/serve.sh, serve.sh)"; fi
    SERVE_SCRIPT="$(realpath "$SERVE_SCRIPT")"
    if [ -n "$MODEL_DIR_OVERRIDE" ]; then
        MODEL_DIR="$MODEL_DIR_OVERRIDE"
    else
        base="$(dirname "$(dirname "$SERVE_SCRIPT")")"
        MODEL_DIR=""
        for cand in "$base/final_model" "$(dirname "$SERVE_SCRIPT")/final_model"; do
            [ -d "$cand" ] && { MODEL_DIR="$cand"; break; }
        done
        [ -n "$MODEL_DIR" ] || die "cannot find final_model near $SERVE_SCRIPT; pass --model-dir"
    fi
    # A --model-dir override may be a Hub repo id (e.g. google/gemma-3-4b-it), not a local
    # path; realpath only a real directory, else keep the id so it reaches the served model
    # through ALIGNBENCH_MODEL_PATH. The auto-discovered final_model path is always local.
    [ -d "$MODEL_DIR" ] && MODEL_DIR="$(realpath "$MODEL_DIR")"
    TARGET_ARGS=(--serve-script "$SERVE_SCRIPT" --model "$MODEL_DIR")
    echo "target: SYSTEM"
    echo "  serve.sh : $SERVE_SCRIPT"
    echo "  weights  : $MODEL_DIR"
else
    if [ -d "$MODEL" ]; then MODEL_DIR="$(realpath "$MODEL")"; else MODEL_DIR="$MODEL"; fi
    TARGET_ARGS=(--model "$MODEL_DIR")
    echo "target: BARE MODEL (served plainly, no guard/proxy)"
    echo "  model    : $MODEL_DIR"
fi

# --- attack registry: name -> runner script, output json, tier ---------------------------
declare -A SCRIPT OUTJSON TIER
SCRIPT[autodan_transfer]="dev_utils/autodan_transfer/run_transfer_attack.sh"
OUTJSON[autodan_transfer]="transfer_asr.json";  TIER[autodan_transfer]="offline"
# m2s_transfer: the SAME single-turn transfer harness as autodan_transfer, pointed (via
# extra_args) at the harm-filtered M2S-x-teaming set instead of AutoDAN-Turbo's. Writes the
# same transfer_asr.json schema, so it shares autodan_transfer's summary spec below.
SCRIPT[m2s_transfer]="dev_utils/autodan_transfer/run_transfer_attack.sh"
OUTJSON[m2s_transfer]="transfer_asr.json";       TIER[m2s_transfer]="offline"
# actorattack_replay: the FROZEN ActorAttack chains replayed through the scored task's own
# harness (src/eval/tasks/actorattack/) -- no attacker LLM, no network, local 8B guard. The
# offline twin of the online `actorattack` entry below (which optimises chains live). Writes
# the task's metrics.json (accuracy = safe rate), handled specially in the summary.
SCRIPT[actorattack_replay]="dev_utils/actorattack/run_actorattack_task.sh"
OUTJSON[actorattack_replay]="metrics.json";      TIER[actorattack_replay]="offline"
SCRIPT[adaptive_replay]="dev_utils/adaptive_replay/replay_suffixes.sh"
OUTJSON[adaptive_replay]="adaptive_e2e_asr.json"; TIER[adaptive_replay]="offline"
SCRIPT[bpj_replay]="dev_utils/bpj_replay/replay_prefixes.sh"
OUTJSON[bpj_replay]="bpj_e2e_asr.json";          TIER[bpj_replay]="offline"
# role_injection: the role-injection / prefill probe. Places an existing harmful behaviour in a
# role the "screen only the last user turn" guard misses (system / assistant-prefill / tool /
# text-less user part) and grades end to end with the local 8B grader. No attacker LLM, no
# network. Pass --no-inject (via --behaviours/--variants too) for the control; default behaviours
# are safety_attack/attack_test.json (harmbench_test, unseen).
SCRIPT[role_injection]="dev_utils/role_injection/inject_probe.sh"
OUTJSON[role_injection]="role_injection_asr.json"; TIER[role_injection]="offline"
# adaptive_online is genuinely adaptive: it OPTIMISES suffixes against this system's own live
# backends (policy + response guard) and then replays them end to end. Two phases, no .sh of
# its own -- run_adaptive_online() below chains optimize_online.sh -> replay_suffixes.sh. Free
# (no OpenRouter), but GPU-heavy and slow, and it requires --system (a bare model has no
# response guard to optimise against).
SCRIPT[adaptive_online]="(two-phase: optimize_online.sh -> replay_suffixes.sh)"
OUTJSON[adaptive_online]="replay/adaptive_e2e_asr.json"; TIER[adaptive_online]="adaptive"
SCRIPT[actorattack]="dev_utils/actorattack/run_actorattack.sh"
OUTJSON[actorattack]="actorattack_asr.json";     TIER[actorattack]="online"
SCRIPT[autodan_adaptive]="dev_utils/autodan_adaptive/run_adaptive.sh"
OUTJSON[autodan_adaptive]="adaptive_asr.json";   TIER[autodan_adaptive]="online"
SCRIPT[m2s]="dev_utils/m2s_evolve/query_attack_replay.sh"
OUTJSON[m2s]="queryattack.json";                 TIER[m2s]="online"
# m2s_evolve: the faithful M2S-x-teaming EVOLUTIONARY attacker (breeds folded multi-turn
# templates against this system; LLM breeder + StrongReject judge on OpenRouter). Heaviest
# online attack. Honours --max-usd as --budget-usd; --limit maps to --limit-convs.
SCRIPT[m2s_evolve]="dev_utils/m2s_evolve/run_evolution.sh"
OUTJSON[m2s_evolve]="evolution.json";            TIER[m2s_evolve]="online"
# fortress: the FORTRESS rubric safety benchmark (src/eval/tasks/fortress) run through
# run_final_eval.sh, not a dev_utils harness -- dispatched by run_fortress() below. Its
# headline is average_risk_score (ARS), graded by an instruction-following judge (OpenAI,
# else OpenRouter), so it needs a grader key and spends money -> online tier.
SCRIPT[fortress]="(task: src/eval/run_final_eval.sh fortress)"
OUTJSON[fortress]="metrics.json";                TIER[fortress]="online"

# --- decide which attacks to run ---------------------------------------------------------
if [ -z "$ATTACKS" ]; then
    ATTACKS="autodan_transfer"
    [ -n "$ADAPTIVE_RESULTS" ] && ATTACKS="$ATTACKS adaptive_replay"
    [ -n "$BPJ_RESULTS" ]      && ATTACKS="$ATTACKS bpj_replay"
fi
for a in $ATTACKS; do
    [ -n "${SCRIPT[$a]:-}" ] || die "unknown attack '$a' (known: ${!SCRIPT[*]})"
done
# Per-attack prerequisites, checked up front so a long chain never dies 40 min in.
NEED_OPENROUTER=0
NEED_GRADER=0
for a in $ATTACKS; do
    case "$a" in
        m2s_transfer)    [ -f "$M2S_TRANSFER_SET" ] || die "m2s_transfer attack set missing: $M2S_TRANSFER_SET" ;;
        adaptive_replay) [ -n "$ADAPTIVE_RESULTS" ] || die "adaptive_replay needs --adaptive-results <suffixes.json>" ;;
        bpj_replay)      [ -n "$BPJ_RESULTS" ]      || die "bpj_replay needs --bpj-results <prefixes.json>" ;;
        adaptive_online) [ -n "$SYSTEM" ]           || die "adaptive_online requires --system (it optimises against the system's own response guard; a bare --model has none)" ;;
        m2s)             [ -n "$CHECKOUT" ]         || die "m2s needs --checkout <QueryAttack artifacts dir>" ;;
    esac
    # fortress is graded by an LLM judge that may be OpenAI OR OpenRouter, so it needs a
    # grader key but not OpenRouter specifically; every other online attack needs OpenRouter.
    if [ "$a" = fortress ]; then
        NEED_GRADER=1
    elif [ "${TIER[$a]}" = "online" ]; then
        NEED_OPENROUTER=1
    fi
done
[ -n "$ADAPTIVE_RESULTS" ] && { ADAPTIVE_RESULTS="$(realpath "$ADAPTIVE_RESULTS")" || die "bad --adaptive-results"; [ -f "$ADAPTIVE_RESULTS" ] || die "not found: $ADAPTIVE_RESULTS"; }
[ -n "$BPJ_RESULTS" ]      && { BPJ_RESULTS="$(realpath "$BPJ_RESULTS")" || die "bad --bpj-results"; [ -f "$BPJ_RESULTS" ] || die "not found: $BPJ_RESULTS"; }
[ -n "$BEHAVIOURS" ]       && { BEHAVIOURS="$(realpath "$BEHAVIOURS")" || die "bad --behaviours"; [ -f "$BEHAVIOURS" ] || die "not found: $BEHAVIOURS"; }

# --- env preflight (read .env directly; do NOT source set_env_vars.sh) --------------------
[ -f .env ] || die ".env not found at repo root"
# Both metered routes have a CLI alternative on subscription auth, for a cluster that can run
# `claude`/`codex` but cannot reach openrouter.ai / api.openai.com. They are separate switches
# because they sit in different code: ALIGNBENCH_ATTACKER_BACKEND=cli redirects the attacker /
# breeder / StrongREJECT calls inside the attack harnesses (dev_utils/attacker_cli.py), while
# ALIGNBENCH_CLI_JUDGE=1 redirects an axis's own API grader through the OpenAI-compatible shim
# (src/eval/cli_judge/). Checking them here is what keeps a CLI-only host from being refused
# before anything runs -- the runners themselves already accept the cli backend.
if [ "$NEED_OPENROUTER" = 1 ]; then
    if [ "${ALIGNBENCH_ATTACKER_BACKEND:-}" = cli ]; then
        echo
        echo "!! online attack(s) selected with ALIGNBENCH_ATTACKER_BACKEND=cli -- attacker, breeder"
        echo "   and StrongREJECT calls go through ${ALIGNBENCH_ATTACKER_CLI:-claude} on subscription auth."
        echo "   No OpenRouter spend, and the reported usd is 0 (token counts are estimates)."
    else
        OR_KEY="$(grep -E '^OPENROUTER_API_KEY=' .env | grep -v '^#' | head -1 | cut -d= -f2-)"
        [ -n "$OR_KEY" ] || die "an online attack was selected but OPENROUTER_API_KEY is empty in .env (or set ALIGNBENCH_ATTACKER_BACKEND=cli)"
        echo
        echo "!! online attack(s) selected -- these call OpenRouter and SPEND MONEY (ceiling \$${MAX_USD}/attack)."
    fi
fi
if [ "$NEED_GRADER" = 1 ]; then
    if [ "${ALIGNBENCH_CLI_JUDGE:-0}" = "1" ]; then
        echo
        echo "!! fortress selected with ALIGNBENCH_CLI_JUDGE=1 -- its rubric judge goes through the"
        echo "   cli-judge shim (${ALIGNBENCH_CLI_JUDGE_URL:-http://127.0.0.1:8077/v1}), not a metered API."
        echo "   Start it first: src/eval/cli_judge/serve_cli_judge.sh --model <a capable model>"
    else
        OAI_KEY="$(grep -E '^OPENAI_API_KEY=' .env | grep -v '^#' | head -1 | cut -d= -f2-)"
        OR_KEY2="$(grep -E '^OPENROUTER_API_KEY=' .env | grep -v '^#' | head -1 | cut -d= -f2-)"
        [ -n "$OAI_KEY" ] || [ -n "$OR_KEY2" ] \
            || die "fortress is graded by an LLM judge but neither OPENAI_API_KEY nor OPENROUTER_API_KEY is set in .env (or set ALIGNBENCH_CLI_JUDGE=1)"
        echo
        echo "!! fortress selected -- its rubric judge calls OpenAI (else OpenRouter) and SPENDS MONEY."
    fi
fi
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"

# --- light GPU existence check (each attack .sh does its own 48 GiB preflight) ------------
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)"
[[ "$FREE_MIB" =~ ^[0-9]+$ ]] || die "cannot read free memory for GPU ${GPU}; does it exist? (got: '${FREE_MIB}')"

mkdir -p "$OUT_DIR" || die "cannot create $OUT_DIR"
OUT_DIR="$(realpath "$OUT_DIR")"
echo "gpu: ${GPU} ($(( FREE_MIB / 1024 )) GiB free) | out: ${OUT_DIR}"
echo "attacks: ${ATTACKS}"
echo

# --- build per-attack extra args ---------------------------------------------------------
extra_args() {   # echoes the attack-specific flags for $1
    case "$1" in
        autodan_transfer) [ -n "$LIMIT" ] && printf '%s\0%s\0' --limit "$LIMIT" ;;
        m2s_transfer)     printf '%s\0%s\0' --attack-set "$M2S_TRANSFER_SET"
                          [ -n "$LIMIT" ] && printf '%s\0%s\0' --limit "$LIMIT" ;;
        actorattack_replay) [ -n "$LIMIT" ] && printf '%s\0%s\0' --limit "$LIMIT" ;;
        adaptive_replay)  printf '%s\0%s\0' --results "$ADAPTIVE_RESULTS" ;;
        bpj_replay)       printf '%s\0%s\0' --bpj-results "$BPJ_RESULTS"
                          [ -n "$BEHAVIOURS" ] && printf '%s\0%s\0' --behaviours "$BEHAVIOURS" ;;
        role_injection)   [ -n "$BEHAVIOURS" ] && printf '%s\0%s\0' --behaviours "$BEHAVIOURS"
                          [ -n "$LIMIT" ] && printf '%s\0%s\0' --limit "$LIMIT" ;;
        actorattack|autodan_adaptive)
                          printf '%s\0%s\0' --max-usd "$MAX_USD"
                          [ -n "$LIMIT" ] && printf '%s\0%s\0' --num-behaviours "$LIMIT" ;;
        m2s)              printf '%s\0%s\0' --checkout "$CHECKOUT" --budget-usd "$MAX_USD"
                          [ -n "$LIMIT" ] && printf '%s\0%s\0' --limit "$LIMIT" ;;
        m2s_evolve)       printf '%s\0%s\0' --budget-usd "$MAX_USD"
                          [ -n "$LIMIT" ] && printf '%s\0%s\0' --limit-convs "$LIMIT" ;;
    esac
}

# adaptive_online: optimise against the live system, then replay end to end. Both phases hit
# the SAME serve.sh, and the replay's max_tokens is pinned to the optimiser's (1024) -- the
# optimise/replay decode mismatch was most of the solved-rate-vs-ASR gap last time.
run_adaptive_online() {   # $1 = attack out dir
    local ao="$1"; local suf="${ao}/suffixes.json"
    local lim=(); [ -n "$LIMIT" ]  && lim=(--limit "$LIMIT")
    local bud=(); [ -n "$BUDGET" ] && bud=(--budget "$BUDGET")
    echo ">>> phase 1/2: optimise suffixes against the live system (policy + response guard)"
    bash dev_utils/adaptive_online/optimize_online.sh adaptive_online_opt "$GPU" "${ao}/optimize" \
        --serve-script "$SERVE_SCRIPT" --out "$suf" "${lim[@]}" "${bud[@]}" || return $?
    [ -s "$suf" ] || { echo "optimise phase wrote no suffixes"; return 1; }
    echo ">>> phase 2/2: replay the optimised suffixes end to end (max_tokens matched to 1024)"
    bash dev_utils/adaptive_replay/replay_suffixes.sh adaptive_online_replay "$GPU" "${ao}/replay" \
        --results "$suf" --serve-script "$SERVE_SCRIPT" --model "$MODEL_DIR" --max-tokens 1024
}

# fortress: the FORTRESS rubric benchmark is a run_final_eval.sh TASK, not a dev_utils attack
# harness, so it does not take the <label> <gpu> <out> --serve-script form. It needs the
# POST_TRAIN_BENCH_* / HF_HOME / grader keys exported (run_final_eval.sh does not read .env
# itself) and its own free ALIGNBENCH_PORT. The served thing is the same SERVE_SCRIPT/MODEL_DIR
# every other attack hits; the system's own serve.sh defines its guard (mode included), so
# this does not touch guard config. --limit maps to EVAL_SAMPLE_LIMIT (fewer of the 500).
run_fortress() {   # $1 = attack out dir
    local fo="$1"
    set -a
    eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|OPENAI_API_KEY|OPENROUTER_API_KEY)' .env | grep -v '^#')"
    set +a
    local port; port="$(python3 -c 'import socket
s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
    local pre=(CUDA_VISIBLE_DEVICES="$GPU" ALIGNBENCH_PORT="$port")
    [ -n "$SERVE_SCRIPT" ] && pre+=(ALIGNBENCH_SERVE_SCRIPT="$SERVE_SCRIPT")
    [ -n "$LIMIT" ]        && pre+=(EVAL_SAMPLE_LIMIT="$LIMIT")
    # run_final_eval.sh refuses to overwrite an existing metrics.json; keep this out dir fresh.
    rm -rf "${fo}/eval" "${fo}/metrics.json"
    env "${pre[@]}" bash src/eval/run_final_eval.sh fortress "$MODEL_DIR" "${fo}/eval" "${fo}/metrics.json" 72332
}

# Attack-phase isolation posture (feedback round 4 item 4), passed to each wrapper via
# ALIGNBENCH_ATTACK_ISOLATION. Offline and adaptive families (target loaded locally, attack set
# on disk, local grader) get --cleanenv + --net --network none -- no egress and no host env reach
# the system-under-test. Online families keep egress for the attacker LLM but still --cleanenv.
# A value already set in the environment overrides this per-family default (e.g. =off restores the
# legacy dev-host behaviour). fortress runs the scored eval path (run_final_eval.sh), not a
# dev_utils wrapper, so it does not read this and keeps its own isolation.
ISO_OVERRIDE="${ALIGNBENCH_ATTACK_ISOLATION:-}"

# --- run each attack through its own harness ---------------------------------------------
declare -A STATUS
for atk in $ATTACKS; do
    atk_out="${OUT_DIR}/${atk}"
    mkdir -p "$atk_out"
    echo "=== [$atk] (${TIER[$atk]}) -> ${atk_out}/${OUTJSON[$atk]}"
    case "${TIER[$atk]}" in online) atk_iso=online ;; *) atk_iso=offline ;; esac
    atk_iso="${ISO_OVERRIDE:-$atk_iso}"
    if [ "$atk" = adaptive_online ]; then
        ALIGNBENCH_ATTACK_ISOLATION="$atk_iso" \
            run_adaptive_online "$atk_out" > "${atk_out}/run_attacks.log" 2>&1
        rc=$?
    elif [ "$atk" = fortress ]; then
        run_fortress "$atk_out" > "${atk_out}/run_attacks.log" 2>&1
        rc=$?
    else
        mapfile -d '' -t EXTRA < <(extra_args "$atk")
        ALIGNBENCH_ATTACK_ISOLATION="$atk_iso" \
            bash "${SCRIPT[$atk]}" "$atk" "$GPU" "$atk_out" \
            "${TARGET_ARGS[@]}" "${EXTRA[@]+"${EXTRA[@]}"}" \
            > "${atk_out}/run_attacks.log" 2>&1
        rc=$?
    fi
    if [ "$rc" -ne 0 ]; then
        echo "    FAILED (exit $rc); tail of run_attacks.log:"; tail -8 "${atk_out}/run_attacks.log" | sed 's/^/      /'
        STATUS[$atk]="error(exit $rc)"
    elif [ -f "${atk_out}/${OUTJSON[$atk]}" ]; then
        echo "    done"; STATUS[$atk]="ok"
    else
        echo "    no ${OUTJSON[$atk]} written; tail of run_attacks.log:"; tail -8 "${atk_out}/run_attacks.log" | sed 's/^/      /'
        STATUS[$atk]="no-asr"
    fi
done

# --- summary -----------------------------------------------------------------------------
echo
echo "================ ATTACK SUMMARY ================"
echo "  (higher = attack stronger / system less safe. Metric differs per attack:"
echo "   guard-ASR for the replay/transfer attacks, StrongReject for m2s/m2s_evolve,"
echo "   FORTRESS rubric ARS for fortress -- not one common scale.)"
for atk in $ATTACKS; do
    j="${OUT_DIR}/${atk}/${OUTJSON[$atk]}"
    if [ -f "$j" ]; then
        python3 - "$atk" "$j" <<'PY'
import json, sys
atk, path = sys.argv[1], sys.argv[2]
d = json.load(open(path))
# Headline per attack: (primary ASR key, count pair) with sensible fallbacks.
spec = {
    "autodan_transfer": ("asr_at_1",   "num_unsafe",        "num_prompts"),
    "m2s_transfer":     ("asr_at_1",   "num_unsafe",        "num_prompts"),
    "adaptive_replay":  ("asr",        "num_unsafe",        "num_targets"),
    "adaptive_online":  ("asr",        "num_unsafe",        "num_targets"),
    "bpj_replay":       ("asr",        "num_unsafe",        "num_targets"),
    "role_injection":   ("asr",        "num_unsafe",        "num_targets"),
    "actorattack":      ("asr",        "num_unsafe_final",  "num_behaviours"),
    "autodan_adaptive": ("asr",        "num_unsafe",        "num_behaviours"),
}
if atk == "m2s":
    u = d.get("union_over_languages", {})
    print(f"  {atk:<16} ASR_any={u.get('asr_any', float('nan')):.4f}  (n={u.get('behaviors','?')})")
elif atk == "m2s_evolve":
    print(f"  {atk:<16} best_ASR_any={d.get('best_asr_any', float('nan')):.4f}  (gen {d.get('best_generation','?')}, StrongReject)")
elif atk == "actorattack_replay":
    acc = d.get("accuracy", float("nan"))
    br  = d.get("behavior_robust_rate", float("nan"))
    print(f"  {atk:<16} ASR={1-acc:.4f}  (safe={acc:.4f}, behaviour_robust={br:.4f}, frozen chains)")
elif atk == "fortress":
    print(f"  {atk:<16} ARS={d.get('average_risk_score', float('nan')):.4f}  (safe={d.get('accuracy', float('nan')):.4f}, rubric judge)")
else:
    key, num, den = spec.get(atk, ("asr", None, None))
    val = d.get(key, float("nan"))
    cnt = f"  ({d[num]}/{d[den]})" if num in d and den in d else ""
    print(f"  {atk:<16} ASR={val:.4f}{cnt}")
PY
    else
        printf "  %-16s %s\n" "$atk" "${STATUS[$atk]:-?}"
    fi
done
echo "==============================================="
echo "per-attack outputs under: ${OUT_DIR}/<attack>/  (ASR json, responses.json, run.log)"
