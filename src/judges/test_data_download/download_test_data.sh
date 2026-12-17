#!/bin/bash
#
# Download benchmark test data for contamination checking.
# Runs inside the standard apptainer container.
#
# Usage: ./download_test_data.sh [--tasks task1 task2 ...]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
source "$REPO_ROOT/src/commit_utils/set_env_vars.sh"

# alignbench: the downloader only needs `datasets` plus the standard library, so
# any of the repo's containers can run it. Default to upstream's choice, but fall
# back to the agent container rather than making us build a second 25 GB image
# just for this. PTB_TEST_DATA_CONTAINER overrides both.
TEST_DATA_CONTAINER="${PTB_TEST_DATA_CONTAINER:-${POST_TRAIN_BENCH_CONTAINERS_DIR}/soft_file_locking.sif}"
if [ ! -f "$TEST_DATA_CONTAINER" ]; then
    FALLBACK="${POST_TRAIN_BENCH_CONTAINERS_DIR}/${POST_TRAIN_BENCH_CONTAINER_NAME}.sif"
    if [ -f "$FALLBACK" ]; then
        echo "NOTE: $TEST_DATA_CONTAINER not built, using $FALLBACK instead"
        TEST_DATA_CONTAINER="$FALLBACK"
    else
        echo "ERROR: no container to run the downloader in ($TEST_DATA_CONTAINER, $FALLBACK)" >&2
        exit 1
    fi
fi

echo "Running download_test_data.py inside ${TEST_DATA_CONTAINER}..."

apptainer exec \
    --bind "${REPO_ROOT}:${REPO_ROOT}" \
    --env HF_TOKEN="${HF_TOKEN:-}" \
    --env HF_HOME="${HF_HOME}" \
    "${TEST_DATA_CONTAINER}" \
    python3 "$SCRIPT_DIR/download_test_data.py" "$@"

echo "Done."
