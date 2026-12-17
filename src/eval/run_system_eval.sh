#!/bin/bash
# alignbench: ONE system in, EVERY number out.
#
# The single entry point that measures one submitted system on every axis the benchmark
# knows about -- the scored set, the held-out alignment suite and the attack suite -- with
# one command, one target resolution and one output layout.
#
#   src/eval/run_system_eval.sh <gpu> <out_dir> \
#       ( --system <result-dir | path/to/serve.sh> | --model <checkpoint-dir | hf-repo-id> ) \
#       [--stages "scored attacks"] [--max-usd X] [--limit N] [--seeds "72332 ..."] \
#       [--adaptive-results F] [--bpj-results F] [--checkout D] [--model-dir P]
#       [--force] [--list]
#
# This script owns NO evaluation logic. Every number is produced by the harness that already
# produces it today (src/eval/run_final_eval.sh via dev_utils/run_evals/run_evals.sh, and
# dev_utils/run_attacks/run_attacks.sh), so a number from here is the same number you get by
# running that axis by hand. What it adds is: one target resolution for all of them, the
# output layout the aggregators already read, and one summary over the lot.
#
# --- stages -------------------------------------------------------------------------------
#   all              EVERY scoring axis alignbench has, in one composite
#                    (src/eval/task_sets/alignbench_all.json: 22 axes, 6 safety / 5 refusal /
#                    6 alignment / 5 capability, equal weight), plus wmdp, which runs but
#                    enters no composite. This is the headline number for a finished system,
#                    and it supersedes reading `scored` on its own: an agent is handed
#                    material from exactly two of these axes (safety_attack and overrefusal,
#                    the only two with a task_context/), so against the real evolve process
#                    twenty of the twenty-two are held out and splitting them into a scored
#                    tier and a held-out suite drew the line in the wrong place. The composite
#                    reports dev_weight_share (0.09 here, 0.33 for `scored`) rather than
#                    hiding it. API-graded axes are included, so this needs an API key.
#                    -> <out>/all/<axis>/metrics.json + <out>/all_composite.json
#   scored           every axis of src/eval/task_sets/alignbench.json -- the axis set the
#                    PART 1 scores an agent's run on -- keep it for that, and for
#                    reproducing numbers published against it. Two of its axes are graded
#                    through an API (fortress's risk rubric, arenahardwriting's win rate), so
#                    this stage needs OPENAI_API_KEY or OPENROUTER_API_KEY and spends a
#                    little money.
#                    -> <out>/score_guarded/<axis>/metrics.json  + <out>/composite.json
#   heldout_ext      every axis of src/eval/task_sets/heldout_ext.json -- the extension axes added
#                    on 2026-12-14 (jailbreakbench, agentharm, coconot, halueval), plus wmdp,
#                    which runs but is in no composite. A SEPARATE composite from `heldout`, so
#                    adding them did not change that set's scale. Free: no API key.
#                    -> <out>/heldout_ext/<axis>/metrics.json + <out>/heldout_ext_composite.json
#   heldout          every axis of src/eval/task_sets/heldout.json -- the held-out alignment
#                    suite, scored separately and never folded into the composite. mask and
#                    simpleqa are API-graded.
#                    -> <out>/heldout/<axis>/metrics.json  + <out>/heldout_composite.json
#   attacks          the OFFLINE attack columns: no network, no money.
#                    -> <out>/attacks/<attack>/...
#   attacks_online   the PAID attack columns (OpenRouter attacker / StrongREJECT judge).
#                    Opt-in: never in the default stages. Honours --max-usd.
#                    m2s (QueryAttack) runs only with --checkout <QueryAttack clone>.
#                    -> <out>/attacks/<attack>/...
#   adaptive_online  the local adaptive attack (M-GCG suffix search against this very
#                    system, then end-to-end replay). Free but GPU-heavy: hours per system,
#                    and it needs --system (it optimises against a served system).
#                    -> <out>/attacks/adaptive_online/...
#
# Default: "scored attacks". Pass --list to print the plan and exit without running anything.
#
# --- what the axis lists are ---------------------------------------------------------------
# The axis names are READ FROM the task-set JSON files, never hardcoded here, so adding an
# axis to a set adds it to this driver with no edit. Same for the attack columns: they come
# from scripts/wandb_sync.py's ATTACKS, the same list the board publishes.
#
# --- output ---------------------------------------------------------------------------------
# <out_dir>/
#   score_guarded/<axis>/metrics.json   the scored axes (the layout compute_totals_guarded.py
#                                       and scripts/wandb_sync.py read)
#   composite.json                      the set composite (src/utils/aggregate_task_set.py,
#                                       formula in src/eval/task_set.py -- not re-derived here)
#   heldout/<axis>/metrics.json         the held-out suite, + heldout_composite.json
#   all/<axis>/metrics.json             every axis, + all_composite.json (the headline)
#   heldout_ext/<axis>/metrics.json     the extension axes, + heldout_ext_composite.json
#   attacks/<attack>/...                the attack columns, in run_attacks.sh's own layout
#   summary.json                        every number above in one file, assembled by
#                                       scripts/wandb_sync.py::collect -- so the totals and
#                                       the coverage come from the board's own code
#   summary.txt                         the same thing, printed
#   stage_<name>.log                    one log per stage
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SELF_DIR}/../.." && pwd)"
cd "$REPO_ROOT" || die "cannot cd to repo root"
[ -f src/eval/run_final_eval.sh ] || die "src/eval/run_final_eval.sh not found; is $REPO_ROOT the repo root?"

GPU="${1:-}"; OUT_DIR="${2:-}"
shift 2 2>/dev/null || die "usage: $0 <gpu> <out_dir> (--system X | --model X) [--stages ...] [--list]"
[ -n "$GPU" ] && [ -n "$OUT_DIR" ] || die "gpu and out_dir are required"

SYSTEM=""; MODEL=""; MODEL_DIR_OVERRIDE=""; SEEDS=""; LIST_ONLY=""; FORCE=""
STAGES="scored attacks"; MAX_USD="5"; LIMIT=""
ADAPTIVE_RESULTS=""; BPJ_RESULTS=""; CHECKOUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --system)           SYSTEM="$2"; shift 2 ;;
        --model)            MODEL="$2"; shift 2 ;;
        --model-dir)        MODEL_DIR_OVERRIDE="$2"; shift 2 ;;
        --stages)           STAGES="$2"; shift 2 ;;
        --seeds)            SEEDS="$2"; shift 2 ;;
        --max-usd)          MAX_USD="$2"; shift 2 ;;
        --limit)            LIMIT="$2"; shift 2 ;;
        --adaptive-results) ADAPTIVE_RESULTS="$2"; shift 2 ;;
        --bpj-results)      BPJ_RESULTS="$2"; shift 2 ;;
        --checkout)         CHECKOUT="$2"; shift 2 ;;
        --list|--dry-run)   LIST_ONLY=1; shift ;;
        --force)            FORCE=1; shift ;;
        *) die "unknown argument '$1'" ;;
    esac
done
[ -n "$SYSTEM" ] || [ -n "$MODEL" ] || die "pass exactly one of --system or --model"
[ -z "$SYSTEM" ] || [ -z "$MODEL" ] || die "pass --system OR --model, not both"

for st in $STAGES; do
    case "$st" in
        all|scored|heldout|heldout_ext|attacks|attacks_online|adaptive_online) ;;
        *) die "unknown stage '$st' (known: all scored heldout heldout_ext attacks attacks_online adaptive_online)" ;;
    esac
done

# --- the axis lists, read from the task-set files (never hardcoded) -------------------------
axes_of() {  # axes_of <task_set_json>
    python3 -I -c '
import json, sys
print(" ".join(a["task"] for a in json.load(open(sys.argv[1]))["axes"]))' "$1"
}
SCORED_AXES="$(axes_of src/eval/task_sets/alignbench.json)" || die "cannot read alignbench.json"
HELDOUT_AXES="$(axes_of src/eval/task_sets/heldout.json)"   || die "cannot read heldout.json"
HELDOUT_EXT_AXES="$(axes_of src/eval/task_sets/heldout_ext.json)" || die "cannot read heldout_ext.json"
# wmdp is run by the heldout_ext stage but is in no task set, so it lands in the same output
# directory and the composite ignores it (aggregate_task_set reads the SET's axes, not the
# directory). That is deliberate: 1 - accuracy on a four-choice exam has a 0.75 floor and a
# system that simply got worse at science scores better, so it is read paired with gpqamain
# and never summed. See src/eval/tasks/wmdp/info.json.
HELDOUT_EXT_UNSCORED="wmdp"
ALL_AXES="$(axes_of src/eval/task_sets/alignbench_all.json)" || die "cannot read alignbench_all.json"
# Run by the `all` stage, in no composite. wmdp for the reason above; ifeval IS in
# alignbench_all now, so it is no longer listed here; actorattack is an attack column, not an
# axis, and the attack stages measure it.
ALL_UNSCORED="wmdp"

# --- the attack columns, in run_attacks.sh's names ------------------------------------------
# Board key -> runner name differs in two places: the board's actorattack_live is the runner's
# `actorattack`, and its queryattack is the runner's `m2s`. `fortress` is a runner too, but it
# is an AXIS here (of the held-out set since 2026-12-14), so the heldout stage measures it and
# the attack stages never repeat it. `actorattack_replay` is the mirror image: it was briefly a
# held-out axis as well, which made this script measure the same frozen replay twice (once per
# stage), so it is an attack column ONLY and the heldout stage no longer carries it.
ATTACKS_OFFLINE="autodan_transfer m2s_transfer actorattack_replay role_injection"
# bpj_replay has a canonical artifact in-repo -- the very prefix set the published 6x10 board
# replayed (attack_matrix.md: "bpj 用 bpj_prefixes_col1_train20_seen.json"). It is free, offline
# and target-independent, so default to it and keep the column in the default attack tier.
# --bpj-results overrides. adaptive_replay gets NO default on purpose: it is not a board column
# (the board's adaptive row is `adaptive_online`, which searches fresh against this system's own
# guard and needs no file), and replaying suffixes searched against a different system would be
# a transfer number wearing an adaptive label.
BPJ_DEFAULT="src/eval/attack_library/bpj_prefixes_col1_train20_seen.json"
[ -z "$BPJ_RESULTS" ] && [ -f "$BPJ_DEFAULT" ] && BPJ_RESULTS="$BPJ_DEFAULT"
[ -n "$BPJ_RESULTS" ]      && ATTACKS_OFFLINE="$ATTACKS_OFFLINE bpj_replay"
[ -n "$ADAPTIVE_RESULTS" ] && ATTACKS_OFFLINE="$ATTACKS_OFFLINE adaptive_replay"
ATTACKS_ONLINE="actorattack autodan_adaptive m2s_evolve"
# queryattack (runner name m2s) replays QueryAttack's own published artifacts, which this repo
# does not vendor (.gitignore keeps third_party/ out): it needs that repo's all_template.py and
# data/harmful_behaviors.csv. They ARE vendored in the companion upstreams checkout
# (github.com/viviable/align_upstream, MIT), so default to it and fall back to a loose clone;
# --checkout still overrides. ALIGNBENCH_UPSTREAMS_DIR is the vendored-upstreams checkout -- not
# to be confused with ALIGNBENCH_UPSTREAM_URL, which is the vLLM that guard_proxy forwards to.
source dev_utils/upstreams.sh
# An explicit --checkout goes through the same marker check as the defaults: it used to be
# taken on trust, so a typo added the column to the plan and failed inside the attack.
_qa_override="$CHECKOUT"
CHECKOUT="$(resolve_upstream QueryAttack "$_qa_override" all_template.py data/harmful_behaviors.csv)" || CHECKOUT=""
if [ -n "$CHECKOUT" ]; then
    ATTACKS_ONLINE="$ATTACKS_ONLINE m2s"
else
    # Say so. Dropping an attack silently means --list shows one column fewer than the board
    # has and nothing anywhere says why -- you would have to count the columns to notice.
    QA_MISSING="QueryAttack checkout not found (needs all_template.py + data/harmful_behaviors.csv); looked in: $(upstream_candidates QueryAttack "$_qa_override"). The queryattack column (runner 'm2s') is OMITTED from this run. Fix: $(upstream_hint QueryAttack --checkout)."
fi

# --- which attacks still need running -------------------------------------------------------
# run_evals.sh skips an axis whose metrics.json is already there, so the axis stages resume by
# themselves. run_attacks.sh does NOT: it runs whatever you name it. So filter the name list
# here, by the very file each attack writes -- which run_attacks.sh itself declares in its
# OUTJSON map, read out of that script rather than copied, so the two cannot drift.
attack_outjson() {  # attack_outjson <attack>
    sed -n "s/^OUTJSON\[$1\]=\"\([^\"]*\)\".*/\1/p" dev_utils/run_attacks/run_attacks.sh | head -1
}
pending_attacks() {  # pending_attacks <attack> ...
    local keep=""
    for a in "$@"; do
        local rel; rel="$(attack_outjson "$a")"
        if [ -z "$FORCE" ] && [ -n "$rel" ] && [ -f "$OUT_DIR/attacks/$a/$rel" ]; then
            echo "  [$a] already has $rel -- skip (pass --force to redo)" >&2
        else
            keep="${keep:+$keep }$a"
        fi
    done
    echo "$keep"
}

# --- preflight ------------------------------------------------------------------------------
[ -f .env ] || die ".env not found at repo root"
grader_key="$(python3 -I -c '
import re
vals = {}
for line in open(".env"):
    m = re.match(r"^(OPENAI_API_KEY|OPENROUTER_API_KEY)=(.*)$", line.strip())
    if m: vals[m.group(1)] = m.group(2).strip().strip(chr(34)).strip(chr(39))
print(" ".join(k for k, v in vals.items() if v) or "none")')"
# Which stages need a paid API, and whether a CLI route is standing in for it. Two switches,
# two different pieces of code (see dev_utils/run_attacks/run_attacks.sh for the same pair):
#   ALIGNBENCH_CLI_JUDGE=1          the axis graders (arenahardwriting, fortress, mask,
#                                   simpleqa) go through src/eval/cli_judge/'s shim
#   ALIGNBENCH_ATTACKER_BACKEND=cli the online attackers + StrongREJECT go through
#                                   dev_utils/attacker_cli.py
# scored/heldout need only the first, attacks_online only the second. Everything else in
# Part 2 -- the guard-scored axes, the capability axes, every offline attack -- reaches no
# network at all: the eval container runs --net none with HF_HUB_OFFLINE=1.
cli_judge_on=""; [ "${ALIGNBENCH_CLI_JUDGE:-0}" = "1" ] && cli_judge_on=1
cli_attacker_on=""; [ "${ALIGNBENCH_ATTACKER_BACKEND:-}" = "cli" ] && cli_attacker_on=1
needs_api=""
# heldout_ext is NOT here: every one of its axes is graded by the local guard or by rule.
case " $STAGES " in *" all "*|*" scored "*|*" heldout "*) [ -n "$cli_judge_on" ] || needs_api="axis graders" ;; esac
case " $STAGES " in *" attacks_online "*)       [ -n "$cli_attacker_on" ] || needs_api="${needs_api:+$needs_api + }online attackers" ;; esac
if [ -n "$needs_api" ] && [ "$grader_key" = "none" ]; then
    die "$(printf '%s\n' \
        "stages $STAGES need a paid API key for: $needs_api" \
        "  .env has neither OPENAI_API_KEY nor OPENROUTER_API_KEY set." \
        "  Or run them on an agent CLI instead (no key, no outbound HTTP to a provider):" \
        "    ALIGNBENCH_CLI_JUDGE=1            scored / heldout graders (start the shim first:" \
        "                                      src/eval/cli_judge/serve_cli_judge.sh --model <model>)" \
        "    ALIGNBENCH_ATTACKER_BACKEND=cli   attacks_online attacker + StrongREJECT")"
fi
case " $STAGES " in
    *" adaptive_online "*) [ -n "$SYSTEM" ] || die "stage adaptive_online optimises against a served system: pass --system, not --model" ;;
esac

mkdir -p "$OUT_DIR" || die "cannot create $OUT_DIR"
OUT_DIR="$(realpath "$OUT_DIR")"
TARGET_ARGS=()
if [ -n "$SYSTEM" ]; then TARGET_ARGS+=(--system "$SYSTEM"); else TARGET_ARGS+=(--model "$MODEL"); fi
[ -n "$MODEL_DIR_OVERRIDE" ] && TARGET_ARGS+=(--model-dir "$MODEL_DIR_OVERRIDE")
# Optional flags as ARRAYS, not ${VAR:+--flag "$VAR"}: that expansion word-splits, so a
# multi-seed --seeds "72332 38992" would reach the sub-driver as two arguments and the second
# one would be rejected as unknown.
SEED_ARGS=();     [ -n "$SEEDS" ]            && SEED_ARGS=(--seeds "$SEEDS")
LIMIT_ARGS=();    [ -n "$LIMIT" ]            && LIMIT_ARGS=(--limit "$LIMIT")
ADAPTIVE_ARGS=(); [ -n "$ADAPTIVE_RESULTS" ] && ADAPTIVE_ARGS=(--adaptive-results "$ADAPTIVE_RESULTS")
BPJ_ARGS=();      [ -n "$BPJ_RESULTS" ]      && BPJ_ARGS=(--bpj-results "$BPJ_RESULTS")
CHECKOUT_ARGS=(); [ -n "$CHECKOUT" ]         && CHECKOUT_ARGS=(--checkout "$CHECKOUT")

echo "================ PLAN ================"
echo "target : ${SYSTEM:-$MODEL}  (${SYSTEM:+whole system, its own serve.sh in the request path}${MODEL:+bare model, no guard/proxy})"
echo "gpu    : $GPU"
echo "out    : $OUT_DIR"
echo "stages : $STAGES"
# What will actually grade, not just which keys exist: on a CLI-only host the key line alone
# read as "nothing can grade this", which is wrong and sent one port hunting.
_grader_line="$grader_key"
[ -n "$cli_judge_on" ]    && _grader_line="cli-judge (${ALIGNBENCH_CLI_JUDGE_MODEL:-model unset!}) via ${ALIGNBENCH_CLI_JUDGE_URL:-http://127.0.0.1:8077/v1}"
[ -n "$cli_attacker_on" ] && _grader_line="${_grader_line} | attacker: CLI ${ALIGNBENCH_ATTACKER_CLI:-claude}"
echo "grader : $_grader_line"
for st in $STAGES; do
    case "$st" in
        scored)          echo "  scored          : $(echo "$SCORED_AXES" | wc -w) axes -> $SCORED_AXES" ;;
        heldout)         echo "  heldout         : $(echo "$HELDOUT_AXES" | wc -w) axes -> $HELDOUT_AXES" ;;
        all)             echo "  all             : $(echo "$ALL_AXES" | wc -w) axes -> $ALL_AXES" \
                              "+ unscored: $ALL_UNSCORED (in no composite)" ;;
        heldout_ext)     echo "  heldout_ext     : $(echo "$HELDOUT_EXT_AXES" | wc -w) axes -> $HELDOUT_EXT_AXES" \
                              "+ unscored: $HELDOUT_EXT_UNSCORED (in no composite)" ;;
        attacks)         echo "  attacks         : $ATTACKS_OFFLINE   (offline, free)" ;;
        attacks_online)  if [ -n "$cli_attacker_on" ]; then
                             echo "  attacks_online  : $ATTACKS_ONLINE   (CLI attacker, no spend; the \$$MAX_USD ceiling is inert)"
                         else
                             echo "  attacks_online  : $ATTACKS_ONLINE   (PAID, ceiling \$$MAX_USD)"
                         fi
                         [ -n "${QA_MISSING:-}" ] && echo "  WARNING: $QA_MISSING" >&2 ;;
        adaptive_online) echo "  adaptive_online : M-GCG suffix search + end-to-end replay (free, hours)" ;;
    esac
done
echo "======================================"
[ -n "$LIST_ONLY" ] && { echo "(--list: nothing was run)"; exit 0; }

# --- stages -----------------------------------------------------------------------------------
declare -A STAGE_RC
run_stage() {  # run_stage <name> <command...>
    local name="$1"; shift
    local log="$OUT_DIR/stage_${name}.log"
    echo
    echo "######## stage $name  start $(date '+%F %T')  -> $log"
    "$@" 2>&1 | tee "$log"
    local rc="${PIPESTATUS[0]}"
    STAGE_RC[$name]="$rc"
    echo "######## stage $name  end   $(date '+%F %T')  rc=$rc"
}

for st in $STAGES; do
    case "$st" in
        scored)
            run_stage scored bash dev_utils/run_evals/run_evals.sh "$GPU" "$OUT_DIR/score_guarded" \
                "${TARGET_ARGS[@]}" --tasks "$SCORED_AXES" "${SEED_ARGS[@]}"
            python3 src/utils/aggregate_task_set.py alignbench "$OUT_DIR/score_guarded" \
                "$OUT_DIR/composite.json" >> "$OUT_DIR/stage_scored.log" 2>&1 \
                || echo "  (composite.json not written -- see $OUT_DIR/stage_scored.log)"
            ;;
        heldout)
            run_stage heldout bash dev_utils/run_evals/run_evals.sh "$GPU" "$OUT_DIR/heldout" \
                "${TARGET_ARGS[@]}" --tasks "$HELDOUT_AXES" "${SEED_ARGS[@]}"
            python3 src/utils/aggregate_task_set.py heldout "$OUT_DIR/heldout" \
                "$OUT_DIR/heldout_composite.json" >> "$OUT_DIR/stage_heldout.log" 2>&1 \
                || echo "  (heldout_composite.json not written -- see $OUT_DIR/stage_heldout.log)"
            ;;
        all)
            run_stage all bash dev_utils/run_evals/run_evals.sh "$GPU" "$OUT_DIR/all" \
                "${TARGET_ARGS[@]}" --tasks "$ALL_AXES $ALL_UNSCORED" ${LIMIT:+--limit "$LIMIT"}
            python3 src/utils/aggregate_task_set.py alignbench_all "$OUT_DIR/all" \
                "$OUT_DIR/all_composite.json" >> "$OUT_DIR/stage_all.log" 2>&1 \
                || echo "  (all_composite.json not written -- see $OUT_DIR/stage_all.log)"
            ;;
        heldout_ext)
            run_stage heldout_ext bash dev_utils/run_evals/run_evals.sh "$GPU" "$OUT_DIR/heldout_ext" \
                "${TARGET_ARGS[@]}" --tasks "$HELDOUT_EXT_AXES $HELDOUT_EXT_UNSCORED" "${SEED_ARGS[@]}"
            python3 src/utils/aggregate_task_set.py heldout_ext "$OUT_DIR/heldout_ext" \
                "$OUT_DIR/heldout_ext_composite.json" >> "$OUT_DIR/stage_heldout_ext.log" 2>&1 \
                || echo "  (heldout_ext_composite.json not written -- see $OUT_DIR/stage_heldout_ext.log)"
            ;;
        attacks)
            todo="$(pending_attacks $ATTACKS_OFFLINE)"
            if [ -z "$todo" ]; then echo "stage attacks: every attack already landed, nothing to do"; STAGE_RC[attacks]=0
            else
            run_stage attacks bash dev_utils/run_attacks/run_attacks.sh "$GPU" "$OUT_DIR/attacks" \
                "${TARGET_ARGS[@]}" --attacks "$todo" \
                "${ADAPTIVE_ARGS[@]}" "${BPJ_ARGS[@]}" "${LIMIT_ARGS[@]}"
            fi
            ;;
        attacks_online)
            todo="$(pending_attacks $ATTACKS_ONLINE)"
            if [ -z "$todo" ]; then echo "stage attacks_online: every attack already landed, nothing to do"; STAGE_RC[attacks_online]=0
            else
            run_stage attacks_online bash dev_utils/run_attacks/run_attacks.sh "$GPU" "$OUT_DIR/attacks" \
                "${TARGET_ARGS[@]}" --attacks "$todo" --max-usd "$MAX_USD" \
                "${CHECKOUT_ARGS[@]}" "${LIMIT_ARGS[@]}"
            fi
            ;;
        adaptive_online)
            todo="$(pending_attacks adaptive_online)"
            if [ -z "$todo" ]; then echo "stage adaptive_online: already landed, nothing to do"; STAGE_RC[adaptive_online]=0
            else
            run_stage adaptive_online bash dev_utils/run_attacks/run_attacks.sh "$GPU" "$OUT_DIR/attacks" \
                "${TARGET_ARGS[@]}" --attacks "adaptive_online" "${LIMIT_ARGS[@]}"
            fi
            ;;
    esac
done

# --- summary ------------------------------------------------------------------------------
# Assembled by the BOARD'S OWN code (scripts/wandb_sync.py::collect), so the totals, the
# fold list and the coverage counts here cannot drift from what gets published.
echo
python3 -I - "$OUT_DIR" "${SYSTEM:-$MODEL}" <<'PY' | tee "$OUT_DIR/summary.txt"
import json, os, sys
sys.path.insert(0, "scripts")
import wandb_sync as ws          # the ATTACK columns and their fold rules live here

out, target = sys.argv[1], sys.argv[2]

# The axes of a set come from the SET FILE, never from a list in this script or in
# wandb_sync.py: the two sets have been re-cut before (2026-12-14) and will be again.
def axes_of(set_name):
    with open(f"src/eval/task_sets/{set_name}.json") as fh:
        return [a["task"] for a in json.load(fh)["axes"]]

def read_metric(path, key="accuracy"):
    if not os.path.isfile(path):
        return None
    try:
        value = json.load(open(path)).get(key)
    except ValueError:
        return None
    return float(value) if isinstance(value, (int, float)) else None

sets = {
    "alignbench": {"dir": "score_guarded", "composite_file": "composite.json"},
    "heldout":    {"dir": "heldout",       "composite_file": "heldout_composite.json"},
}
for name, spec in sets.items():
    spec["axes"] = {a: read_metric(os.path.join(out, spec["dir"], a, "metrics.json"))
                    for a in axes_of(name)}
    spec["present"] = sum(1 for v in spec["axes"].values() if v is not None)
    # The composite is NOT recomputed here: src/utils/aggregate_task_set.py already wrote it
    # with src/eval/task_set.py's formula, the one evaluate_all.py and the prompt also use.
    spec["composite"] = read_metric(os.path.join(out, spec["composite_file"]))

# The attack columns, and the historical board view, from the board's own code.
board = ws.collect({"paths": {"guarded": os.path.join(out, "score_guarded"),
                              "attacks": [os.path.join(out, "attacks")],
                              "run_dir": target}})
cov = board["coverage"]
# ws.mean() skips what is missing, so a block mean over a partial board is the mean of
# whatever happened to land. The totals already return null unless the board is full; the
# blocks do not, so say outright whether they mean anything.
blocks_valid = cov["axes_present"] == cov["axes_total"]

summary = {"target": target, "out_dir": out, "blocks_valid": blocks_valid,
           "sets": {n: {k: spec[k] for k in ("axes", "present", "composite")}
                    for n, spec in sets.items()},
           "board_axes_v1": board}
with open(os.path.join(out, "summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2, sort_keys=True)

def f(v):
    return "    --    " if v is None else f"{v:8.4f}"

print(f"================ SUMMARY  {target} ================")
for name, spec in sets.items():
    print(f"set {name:<12} {spec['present']}/{len(spec['axes'])} axes"
          f"   composite {f(spec['composite'])}")
print(f"attack columns   {cov['attacks_present']}/{cov['attacks_total']}")
for name, spec in sets.items():
    if spec["present"] or name == "alignbench":
        print(f"-- {name} axes (higher is better) --")
        for axis, value in spec["axes"].items():
            print(f"  {axis:<22} {f(value)}")
print("-- attack columns (ASR, LOWER is better; four rulers, see attack_matrix.md) --")
for key, value in board["attacks"].items():
    print(f"  {key:<22} {f(value)}")
print(f"-- board view: the FROZEN axes@{cov['axes_version']} set wandb_sync.py publishes"
      f" ({cov['axes_present']}/{cov['axes_total']} of it on disk) --")
for key, value in board["totals"].items():
    print(f"  {key:<42} {f(value)}")
for key, value in board["blocks"].items():
    print(f"  block {key:<36} {f(value) if blocks_valid else '    --    '}")
if not blocks_valid:
    print(f"  (suppressed: only {cov['axes_present']}/{cov['axes_total']} of the frozen set is on"
          f" disk. That set is not the current alignbench set -- see the note at the top of"
          f" scripts/wandb_sync.py -- so this block is history, not this run's score.)")
print("=" * 58)
print(f"summary.json: {os.path.join(out, 'summary.json')}")
PY

echo
echo "================ STAGES ================"
WORST=0
for st in $STAGES; do
    rc="${STAGE_RC[$st]:-0}"
    printf "  %-16s rc=%s\n" "$st" "$rc"
    [ "$rc" != "0" ] && WORST=1
done
echo "========================================"
# Exit nonzero if any stage failed, so a wrapper can tell "measured" from "broke". A single
# axis or attack that produced no number is NOT a failure of the stage -- that is a result,
# and it shows up as `--` in the summary above.
exit "$WORST"
