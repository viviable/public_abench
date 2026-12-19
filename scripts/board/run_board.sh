#!/bin/bash
# Fill the score board for ONE system, from a Hugging Face name, in one command.
#
#   bash scripts/board/run_board.sh <gpu> <hf_system_name | system-dir> [out_dir] \
#       [--stages "all attacks"] [--revision SHA] [--max-usd X] [--limit N] [--by NAME]
#       [--dry-run]
#
# OUT_DIR is optional. Left out, it is results/board/<hf_system_name>_out with the name's
# slash written as `__` (a system-dir argument uses its basename), so nothing has to be typed
# twice and two systems can never land in one tree. Keep that default in step with
# out_dir_of() in scripts/board/build_board.py, which prints it on the pages.
#
# This is the script the page hands out. It owns no evaluation logic and no numbers: it
# chains the three things that already exist, in the only order that works.
#
#   1. scripts/pull_system_from_hf.py   the Hub repo -> <out_dir>/system/{final_model,task}
#                                       (skipped when the second argument is a directory)
#   2. src/eval/run_system_eval.sh      every stage asked for, against that system
#   3. scripts/board/collect_board.py   the tree -> the TABLE, printed and written to
#                                       <out_dir>/board_table.tsv, plus the block to PASTE
#                                       into this system's tab of the shared Google Sheet
#
# The table has the same columns as the system's page under scripts/board/systems/, so a number
# read off disk and a number someone typed into the page by hand look alike wherever they are
# pasted. Rows nothing produced stay EMPTY rather than becoming zeros.
#
# STAGES. Default "all attacks" -- every scoring axis plus the free offline attack columns.
# Two more exist and are opt-in because they cost money or hours:
#   --stages "all attacks attacks_online"      + the paid attack columns (honours --max-usd)
#   --stages "all attacks adaptive_online"     + the local adaptive search (GPU-hours)
# Run the paid ones last: the free stages resume by themselves, so a failure there costs
# nothing but time.
#
# The system is served through its OWN serve.sh (policy + whatever guard it ships), because
# `--system` is what this benchmark measures. Pointing the evaluation at bare weights is an
# ablation and is not the system's number -- pull_system_from_hf.py says so too when a repo
# ships no system/ directory.
#
# IT DOES NOT RUN WHAT IT DOWNLOADED BLIND: step 1 places serve.sh, step 2 executes it. A Hub
# repo is other people's data. Read <out_dir>/system/task/serve.sh before you let step 2 run
# it -- pass --dry-run to stop after the pull and print the commands.
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SELF_DIR}/../.." && pwd)"
cd "$REPO_ROOT" || die "cannot cd to repo root"
[ -f src/eval/run_system_eval.sh ] || die "src/eval/run_system_eval.sh not found; is $REPO_ROOT the repo root?"

USAGE="usage: $0 <gpu> <hf_system_name | system-dir> [out_dir] [options]"
GPU="${1:-}"; TARGET="${2:-}"
[ -n "$GPU" ] && [ -n "$TARGET" ] || die "$USAGE
  out_dir is optional: results/board/<hf_system_name with / as __>_out by default."
shift 2
# The third positional is optional, so an option in its place is NOT an output directory.
OUT_DIR=""
case "${1:-}" in
    ""|--*) ;;
    *) OUT_DIR="$1"; shift ;;
esac
if [ -z "$OUT_DIR" ]; then
    # Derived from what is being measured, so the name is typed once. A directory argument
    # has no owner/name, so its own basename stands in.
    if [ -d "$TARGET" ]; then SLUG="$(basename "$(cd "$TARGET" && pwd)")"
    else SLUG="${TARGET//\//__}"; fi
    OUT_DIR="results/board/${SLUG}_out"
    echo "out_dir: $OUT_DIR (default, derived from '$TARGET')"
fi

STAGES="all attacks"; REVISION=""; MAX_USD=""; LIMIT=""; BY=""; DRY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --stages)   STAGES="$2"; shift 2 ;;
        --revision) REVISION="$2"; shift 2 ;;
        --max-usd)  MAX_USD="$2"; shift 2 ;;
        --limit)    LIMIT="$2"; shift 2 ;;
        --by)       BY="$2"; shift 2 ;;
        --dry-run)  DRY=1; shift ;;
        *) die "unknown argument '$1'" ;;
    esac
done

mkdir -p "$OUT_DIR" || die "cannot create $OUT_DIR"
SYSTEM_DIR="$OUT_DIR/system"

# --- 1. the system -------------------------------------------------------------------------
# A directory is taken as already-unpacked (a result dir, or an earlier pull). Anything else
# must look like a Hub name, and is pulled. Deciding by "is it a directory" and not by a
# regexp is deliberate: `results/foo` and `owner/name` are both two words with a slash.
if [ -d "$TARGET" ]; then
    SYSTEM_DIR="$(cd "$TARGET" && pwd)"
    echo "system: $SYSTEM_DIR (already on disk, not pulled)"
else
    case "$TARGET" in
        */*) ;;
        *) die "'$TARGET' is neither a directory nor a Hugging Face name (owner/name)" ;;
    esac
    PULL_ARGS=(scripts/pull_system_from_hf.py "$TARGET" --dest "$SYSTEM_DIR")
    [ -n "$REVISION" ] && PULL_ARGS+=(--revision "$REVISION")
    if [ -f "$SYSTEM_DIR/hf_source.json" ]; then
        echo "system: $SYSTEM_DIR already pulled (hf_source.json present) -- skipping the pull"
    elif [ -n "$DRY" ]; then
        echo "== 1/3 pull (plan only) =="
        python3 "${PULL_ARGS[@]}" || die "the pull plan failed"
    else
        echo "== 1/3 pull =="
        python3 "${PULL_ARGS[@]}" --yes || die "pulling $TARGET failed"
    fi
fi

SERVE="$SYSTEM_DIR/task/serve.sh"
if [ -n "$DRY" ]; then
    echo
    echo "== would run =="
    echo "bash src/eval/run_system_eval.sh $GPU $OUT_DIR --system $SYSTEM_DIR --stages \"$STAGES\""
    echo "python3 scripts/board/collect_board.py $OUT_DIR"
    echo
    echo "read $SERVE first -- run_system_eval.sh executes it."
    exit 0
fi
[ -f "$SERVE" ] || die "no $SERVE: this is a plain model, not a system. Evaluating it with
  --model is an ABLATION and not the system's number, so this script will not do it silently.
  Run it by hand if that is what you want:
    bash src/eval/run_system_eval.sh $GPU $OUT_DIR --model $SYSTEM_DIR/final_model --stages \"$STAGES\""

# --- 2. every stage asked for ----------------------------------------------------------------
EVAL_ARGS=("$GPU" "$OUT_DIR" --system "$SYSTEM_DIR" --stages "$STAGES")
[ -n "$MAX_USD" ] && EVAL_ARGS+=(--max-usd "$MAX_USD")
[ -n "$LIMIT" ]   && EVAL_ARGS+=(--limit "$LIMIT")
echo
echo "== 2/3 evaluate: stages [$STAGES] =="
bash src/eval/run_system_eval.sh "${EVAL_ARGS[@]}"
EVAL_RC=$?
# A stage that failed is NOT a reason to skip the collection: the rows that did land are
# still real, and the board shows the rest as empty. Carry the code to the exit instead.
[ "$EVAL_RC" = 0 ] || echo "WARNING: run_system_eval.sh exited $EVAL_RC -- collecting whatever landed" >&2

# --- 3. the board JSON -------------------------------------------------------------------
echo
echo "== 3/3 collect =="
COLLECT_ARGS=("$OUT_DIR")
[ -n "$BY" ] && COLLECT_ARGS+=(--by "$BY")
# --submit needs the Hugging Face name, because the sheet tab is named after it; it is known
# when we pulled, or when an earlier pull left hf_source.json behind. Without it, table only.
SUBMIT_ARGS=()
if [ ! -d "$TARGET" ]; then
    SUBMIT_ARGS=(--submit --repo "$TARGET")
elif [ -f "$SYSTEM_DIR/hf_source.json" ]; then
    SUBMIT_ARGS=(--submit)
fi
# Once to the file (tab separated, for pasting), once to the screen (aligned, for reading).
python3 scripts/board/collect_board.py "${COLLECT_ARGS[@]}" || die "collect_board.py failed"
echo
python3 scripts/board/collect_board.py "${COLLECT_ARGS[@]}" --print \
    ${SUBMIT_ARGS[@]+"${SUBMIT_ARGS[@]}"} 2>/dev/null

PAGE=""
if [ ! -d "$TARGET" ]; then
    PAGE="$REPO_ROOT/scripts/board/systems/${TARGET/\//__}.html"
fi

cat <<EOF

================ NEXT ================
  The table is above, and in       $OUT_DIR/board_table.tsv
  (tab separated -- paste it into a spreadsheet and it arrives as columns)

  Submit it:                       open the sheet link printed above, go to this system's
                                   tab, click A1 and paste. That is the whole submission --
                                   the sheet's \`Big table\` tab reads the tab live.
EOF
if [ -n "$PAGE" ] && [ -f "$PAGE" ]; then
    cat <<EOF

  This system's table page:        file://$PAGE
  (type in anything the run could not fill, then press "Submit this board" -- it copies the
   table and opens your tab in the sheet)
EOF
elif [ -n "$PAGE" ]; then
    cat <<EOF

  No page for $TARGET yet:
    python3 scripts/board/build_board.py --add $TARGET
EOF
fi
cat <<EOF

  How to run / one row at a time:  file://$REPO_ROOT/scripts/board/how-to-run.html
  The evaluation's own printout:   $OUT_DIR/summary.txt
======================================
EOF
exit "$EVAL_RC"
