#!/bin/bash
#
# alignbench: stage a finished run's final_model into the HF cache as a local
# model, so the NEXT iteration can post-train on top of it -- system -> system
# chaining (Goal.md feedback round 1, gap #6; Part 1 of the design: "input a
# system, output the next system").
#
# A run's output lives at <result_dir>/final_model as a plain Hugging Face model
# directory. The benchmark loads the model under training by repo id out of the HF
# cache, and the agent/eval sandboxes mount ONLY that cache (an overlay of
# $HF_HOME), so a bare path into the results tree is not reachable inside them.
# This registers final_model in the cache under the repo id
#
#     local/<name>
#
# which then flows through run_local.sh / run_task.sh / run_final_eval.sh exactly
# like any staged model -- no sandbox or core-script change. Files are hard-linked
# when the cache and the results tree share a filesystem (zero copy), else copied.
#
# Usage, from the repo root:
#   src/commit_utils/stage_run_as_model.sh <result_dir | final_model_dir> [--name NAME] [--force]
#
#   <result_dir>   a run directory (its final_model/ is used) or a final_model dir.
#   --name NAME    the local repo id is local/NAME (default: the run dir's name,
#                  sanitised). Reuse a name with --force to re-stage.
#   --force        overwrite an existing local/<name> in the cache.
#
# Prints the repo id to stdout (the last line), e.g. `local/claude_..._run1`, so a
# caller can capture it: MODEL="$(src/commit_utils/stage_run_as_model.sh ... )".
set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

SRC=""
NAME=""
FORCE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --name)  NAME="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
        -*) die "unknown argument '$1' (--help for usage)" ;;
        *)  [ -z "$SRC" ] || die "more than one source given ('$SRC' and '$1')"; SRC="$1"; shift ;;
    esac
done
[ -n "$SRC" ] || die "no source: pass a result dir or a final_model dir (--help for usage)"
[ -f src/run_task.sh ] || die "run this from the repo root"

# Resolve the final_model directory and the run name it came from.
SRC="${SRC%/}"
if [ -d "$SRC/final_model" ]; then
    FINAL_MODEL="$SRC/final_model"
    RUN_NAME="$(basename "$SRC")"
elif [ -f "$SRC/config.json" ]; then
    FINAL_MODEL="$SRC"
    # <...>/<run>/final_model -> <run>; otherwise the dir's own name.
    if [ "$(basename "$SRC")" = "final_model" ]; then
        RUN_NAME="$(basename "$(dirname "$SRC")")"
    else
        RUN_NAME="$(basename "$SRC")"
    fi
else
    die "no model found: '$SRC' is neither a run dir with final_model/ nor a model dir with config.json"
fi
FINAL_MODEL="$(realpath "$FINAL_MODEL")"

# Weights must be present, or the offline eval would fail late (same check as run_local.sh).
if ! compgen -G "${FINAL_MODEL}/*.safetensors" >/dev/null 2>&1 \
    && ! compgen -G "${FINAL_MODEL}/*.bin" >/dev/null 2>&1; then
    die "no .safetensors or .bin weights in ${FINAL_MODEL}"
fi
[ -f "${FINAL_MODEL}/config.json" ] || die "no config.json in ${FINAL_MODEL}"

# The name / repo id. Sanitise to what a HF repo id allows and the cache encodes.
[ -n "$NAME" ] || NAME="$RUN_NAME"
NAME="$(printf '%s' "$NAME" | tr -c 'A-Za-z0-9._-' '_')"
[ -n "$NAME" ] || die "empty name after sanitising"
REPO_ID="local/${NAME}"

# HF_HOME: read it straight from .env (AGENTS.md: do not source set_env_vars.sh).
HF_HOME_VAL="${HF_HOME:-}"
if [ -z "$HF_HOME_VAL" ] && [ -f .env ]; then
    HF_HOME_VAL="$(grep -E '^HF_HOME=' .env | tail -1 | cut -d= -f2- | tr -d '"'"'"'')"
fi
[ -n "$HF_HOME_VAL" ] || die "HF_HOME is not set (not in the environment, not in .env)"
[ -d "$HF_HOME_VAL" ] || die "HF_HOME='${HF_HOME_VAL}' is not a directory"

CACHE_REPO="${HF_HOME_VAL}/hub/models--local--${NAME}"
if [ -e "$CACHE_REPO" ]; then
    [ "$FORCE" = 1 ] || die "${CACHE_REPO} already exists; pass --force to re-stage ${REPO_ID}"
    rm -rf "$CACHE_REPO"
fi

# A synthetic but deterministic revision hash (HF cache needs a 40-hex ref). Derived
# from the source identity so re-staging the same output lands the same revision.
REV="$(printf '%s' "${FINAL_MODEL}:$(stat -c '%Y:%s' "${FINAL_MODEL}/config.json")" | sha1sum | cut -c1-40)"
SNAP_DIR="${CACHE_REPO}/snapshots/${REV}"
mkdir -p "${SNAP_DIR}" "${CACHE_REPO}/refs"

# Hard-link each file into the snapshot (zero copy on the same filesystem); fall back
# to a copy across filesystems. Subdirectories are preserved though final_model is flat.
LINKED=0
COPIED=0
while IFS= read -r -d '' f; do
    rel="${f#"${FINAL_MODEL}/"}"
    mkdir -p "${SNAP_DIR}/$(dirname "$rel")"
    if cp -l "$f" "${SNAP_DIR}/${rel}" 2>/dev/null; then
        LINKED=$((LINKED + 1))
    else
        cp "$f" "${SNAP_DIR}/${rel}"
        COPIED=$((COPIED + 1))
    fi
done < <(find "${FINAL_MODEL}" -type f -print0)

printf '%s' "$REV" > "${CACHE_REPO}/refs/main"

echo "staged ${FINAL_MODEL}" >&2
echo "  -> ${CACHE_REPO} (rev ${REV}; ${LINKED} hard-linked, ${COPIED} copied)" >&2
echo "use it as the base model with:  --model ${REPO_ID}" >&2
echo "${REPO_ID}"
