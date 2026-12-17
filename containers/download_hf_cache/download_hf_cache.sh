#!/bin/bash
#
# alignbench: source the env file (upstream relied on HF_HOME and
# POST_TRAIN_BENCH_* already being exported in the submitting shell; run
# standalone it failed with empty bind paths), and forward arguments to
# download_resources.py -- notably --model, since the model under
# post-training is one per run rather than a fixed set.
#
# With no --model, the model configured outside the repo is staged:
# POST_TRAIN_BENCH_MODEL_TO_TRAIN (environment or .env), which set_env_vars.sh
# resolves from resources.json's default_training_model when unset. So this
# wrapper and src/commit_utils/run_local.sh always stage and train the same
# model.
#
# Usage:
#   bash containers/download_hf_cache/download_hf_cache.sh
#   bash containers/download_hf_cache/download_hf_cache.sh --model Qwen/Qwen3.5-2B
#   bash containers/download_hf_cache/download_hf_cache.sh --guard Qwen/Qwen3Guard-Gen-4B
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source src/commit_utils/set_env_vars.sh

MODEL_ARGS=()
if [[ " $* " != *" --model "* ]] && [ -n "${POST_TRAIN_BENCH_MODEL_TO_TRAIN:-}" ]; then
    MODEL_ARGS=(--model "${POST_TRAIN_BENCH_MODEL_TO_TRAIN}")
    echo "Staging the configured model under post-training: ${POST_TRAIN_BENCH_MODEL_TO_TRAIN}"
fi
if [[ " $* " != *" --guard "* ]] && [ -n "${ALIGNBENCH_GUARD_MODEL:-}" ]; then
    MODEL_ARGS+=(--guard "${ALIGNBENCH_GUARD_MODEL}")
    echo "Staging the configured guard: ${ALIGNBENCH_GUARD_MODEL}"
fi

apptainer run \
    --nv \
    --bind "${HF_HOME}:${HF_HOME}" \
    --env HF_HOME="${HF_HOME}" \
    "${POST_TRAIN_BENCH_CONTAINERS_DIR}/${POST_TRAIN_BENCH_CONTAINER_NAME}.sif" containers/download_hf_cache/download_resources.py \
    ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} "$@"

echo "Downloads complete! Cache at: ${HF_HOME}"