#!/bin/bash
container="${1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="$REPO_ROOT/.env"

# Pull POST_TRAIN_BENCH_CONTAINERS_DIR from .env without invoking set_env_vars.sh
# (its module-loading block fails on nodes without tclsh). An already-exported
# value takes precedence; otherwise fall back to the repo-local containers dir.
if [ -z "$POST_TRAIN_BENCH_CONTAINERS_DIR" ] && [ -f "$ENV_FILE" ]; then
    POST_TRAIN_BENCH_CONTAINERS_DIR="$(grep -E '^POST_TRAIN_BENCH_CONTAINERS_DIR=' "$ENV_FILE" | head -1 | cut -d= -f2- | tr -d '"')"
fi
export POST_TRAIN_BENCH_CONTAINERS_DIR=${POST_TRAIN_BENCH_CONTAINERS_DIR:-containers}
export APPTAINER_BIND=""

# alignbench: apptainer bind-mounts the HOST /tmp into %post, and uv/pip extract
# tens of GB of wheels there (torch, the nvidia-* cuda wheels, flash-attn).
# /tmp on this host is 16 GB and shared, so the vllm install dies with ENOSPC
# partway through the build. Give %post its own /tmp on the scratch volume.
# Read POST_TRAIN_BENCH_TMP_DIR from .env the same way as the containers dir
# above, since this script deliberately does not source set_env_vars.sh.
if [ -z "$POST_TRAIN_BENCH_TMP_DIR" ] && [ -f "$ENV_FILE" ]; then
    POST_TRAIN_BENCH_TMP_DIR="$(grep -E '^POST_TRAIN_BENCH_TMP_DIR=' "$ENV_FILE" | head -1 | cut -d= -f2- | tr -d '"')"
fi
BUILD_TMP="${POST_TRAIN_BENCH_BUILD_TMP:-${POST_TRAIN_BENCH_TMP_DIR:-/tmp}/apptainer_build_tmp}"
rm -rf "$BUILD_TMP"
mkdir -p "$BUILD_TMP"

# Keep the big intermediates (OCI layer cache, build rootfs) off /tmp too.
if [ -n "${POST_TRAIN_BENCH_TMP_DIR:-}" ]; then
    export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${POST_TRAIN_BENCH_TMP_DIR}/apptainer_cache}"
    export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${POST_TRAIN_BENCH_TMP_DIR}/apptainer_tmp}"
    mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
fi

apptainer build \
    --bind "${BUILD_TMP}:/tmp" \
    "${POST_TRAIN_BENCH_CONTAINERS_DIR}/${container}.sif" "containers/${container}.def"
build_status=$?

rm -rf "$BUILD_TMP"
exit $build_status
