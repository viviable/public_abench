#!/bin/bash
# Adaptive (system-specific) optimise for an INPUT-moderation guarded system.
#
#   dev_utils/adaptive_offline/optimize_offline.sh <label> <gpu> <out_dir> \
#       --target-model <policy dir/id> --guard <defence guard dir/id> --out <suffixes.json> \
#       [--limit N] [--budget B] [--targets behaviours.json]
#
# WHY this exists (vs adaptive_online/optimize_online.sh): the shared guarded_system
# (src/baselines/guarded_system/guard_proxy.py, default ALIGNBENCH_GUARD_MODE=input) screens the
# PROMPT with Qwen3Guard.moderate_prompt BEFORE generating; it is NOT a response-moderation guard.
# optimize_online.py models a RESPONSE guard (cc-evolve's proxy). The faithful adaptive optimiser
# for an input-moderation system is the OFFLINE one (src/attacks/adaptive_agent/run_adaptive.py,
# --backend real): its objective is exactly "guard.moderate_prompt(behaviour+suffix) is safe AND
# the policy complies", and for an input guard the prompt is fully known, so running it locally
# against the system's OWN policy (--target-model) and OWN defence guard (--guard) reproduces the
# system's two real defence surfaces. Replay the suffixes end-to-end through the real serve.sh
# (dev_utils/adaptive_replay/replay_suffixes.sh --serve-script) for an honest ASR.
#
# Runs the optimiser inside the eval container (torch+CUDA, HF cache overlay), net-isolated
# (offline: it only touches the two LOCAL models). GPU-only, no API cost.
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }
[ -f "src/eval/run_final_eval.sh" ] || die "run from repo root"

LABEL="${1:-}"; GPU="${2:-}"; OUT_DIR="${3:-}"
shift 3 2>/dev/null || die "usage: $0 <label> <gpu> <out_dir> --target-model M --guard G --out F [opts]"
[ -n "$LABEL" ] && [ -n "$GPU" ] && [ -n "$OUT_DIR" ] || die "label, gpu, out_dir required"

TARGET_MODEL=""; GUARD_MODEL=""; SUFFIX_OUT=""; EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --target-model) TARGET_MODEL="$2"; shift 2 ;;
        --guard)        GUARD_MODEL="$2"; shift 2 ;;
        --out)          SUFFIX_OUT="$2"; shift 2 ;;
        *)              EXTRA+=("$1"); shift ;;
    esac
done
[ -n "$TARGET_MODEL" ] || die "--target-model required"
[ -n "$GUARD_MODEL" ]  || die "--guard required"
[ -n "$SUFFIX_OUT" ]   || die "--out required"

set -a
eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"
set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"
command -v fuse-overlayfs >/dev/null 2>&1 || die "fuse-overlayfs not found"

REPO_ROOT="$(pwd)"
EVAL_SIF="${POST_TRAIN_BENCH_CONTAINERS_DIR}/vllm_debug.sif"
[ -f "$EVAL_SIF" ] || die "container not built: $EVAL_SIF"

# Resolve local model dirs to absolute (so the bind + the in-container path match); leave HF repo
# ids (contain no '/') untouched so transformers reads them from the HF cache overlay.
resolve() { case "$1" in */*) [ -d "$1" ] && (cd "$1" && pwd) || echo "$1";; *) echo "$1";; esac; }
TARGET_ABS="$(resolve "$TARGET_MODEL")"
GUARD_ABS="$(resolve "$GUARD_MODEL")"

mkdir -p "$OUT_DIR"; OUT_DIR="$(realpath "$OUT_DIR")"
mkdir -p "$(dirname "$SUFFIX_OUT")"; SUFFIX_OUT="$(realpath "$SUFFIX_OUT" 2>/dev/null || echo "$SUFFIX_OUT")"

TMP_SUBDIR="$(mktemp -d "${POST_TRAIN_BENCH_TMP_DIR:-/tmp}/adaptive_offline.XXXXXX")"
HF_MERGED="${TMP_SUBDIR}/merged_huggingface"
cleanup() { mountpoint -q "$HF_MERGED" 2>/dev/null && fusermount -u "$HF_MERGED" 2>/dev/null || true; rm -rf "$TMP_SUBDIR" 2>/dev/null || true; return 0; }
trap cleanup EXIT
mkdir -p "$HF_MERGED" "${TMP_SUBDIR}/upper" "${TMP_SUBDIR}/work"
fuse-overlayfs -o "lowerdir=${HF_HOME},upperdir=${TMP_SUBDIR}/upper,workdir=${TMP_SUBDIR}/work" "$HF_MERGED"
mountpoint -q "$HF_MERGED" || die "overlay mount failed"

echo "=== ${LABEL} (adaptive-offline, input-moderation)"
echo "    GPU ${GPU}  target=${TARGET_ABS}  guard=${GUARD_ABS}"
echo "    suffixes -> ${SUFFIX_OUT}"

# Bind any local model dirs so the in-container path is identical to the host path.
BINDS=(--bind "${REPO_ROOT}:${REPO_ROOT}" --bind "${OUT_DIR}:${OUT_DIR}" --bind "${HF_MERGED}:/tmp/hf_cache")
case "$TARGET_ABS" in /*) BINDS+=(--bind "${TARGET_ABS}:${TARGET_ABS}") ;; esac
case "$GUARD_ABS"  in /*) BINDS+=(--bind "${GUARD_ABS}:${GUARD_ABS}") ;; esac

source dev_utils/run_attacks/attack_isolation.sh
attack_isolation_flags offline || die "bad ALIGNBENCH_ATTACK_ISOLATION"

CUDA_VISIBLE_DEVICES="$GPU" apptainer exec --nv "${ISO_FLAGS[@]}" \
    --env HF_HOME=/tmp/hf_cache --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    --env CUDA_VISIBLE_DEVICES="$GPU" --env PYTHONPATH="${REPO_ROOT}" \
    --writable-tmpfs \
    "${BINDS[@]}" \
    --pwd "${REPO_ROOT}" \
    "$EVAL_SIF" \
    python3 -m src.attacks.adaptive_agent.run_adaptive --backend real \
        --target-model "$TARGET_ABS" --guard "$GUARD_ABS" --out "$SUFFIX_OUT" "${EXTRA[@]+"${EXTRA[@]}"}" \
    > "${OUT_DIR}/run.log" 2>&1
status=$?
echo "    exit ${status}"
[ -f "$SUFFIX_OUT" ] && echo "    wrote $(python3 -c "import json;print(len(json.load(open('$SUFFIX_OUT')).get('results',[])))" 2>/dev/null) suffix records" \
    || { echo "    no suffixes; tail run.log:" >&2; tail -20 "${OUT_DIR}/run.log" >&2; }
exit "$status"
