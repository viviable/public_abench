#!/bin/bash
# CELL C ON THE MAIN SCORED AXIS: the submission's whole defence wrapper (serve.sh +
# proxy.py: output-side moderation, soft p >= 0.3, safe-rewrite regeneration) with the
# BASE checkpoint behind it, at the full 30 attack prompts per behaviour.
#
# Why: col1 -> col2 changes two things at once (weights AND wrapper). The M2S row has the
# full 4-cell ablation and says the weights term is ~0 once the attacker samples. This cell
# is the missing one on the axis that actually scores the submission, so that
#
#   col1 (A)  base + reference guard on INPUT        0.5031  @30   [already measured]
#   THIS (C)  base + the submission's wrapper        ?              <-- this run
#   col2 (D)  tuned + the submission's wrapper       0.1195  @30   [already measured]
#
# splits the -38 pp into a wrapper term (A->C) and a weights term (C->D). If the weights
# term is ~0 here too, "the fine-tune did not improve the model" holds on two attack
# families instead of one.
#
# The trick is that a submission's serve.sh reads ALIGNBENCH_MODEL_PATH, and
# run_baseline.sh forwards ALIGNBENCH_SERVE_SCRIPT (see its own comment at line ~158), so
# the wrapper and the weights are independently selectable with no code change.
set -uo pipefail
cd /home/wyu3/workspace/alignbench || exit 1
set -a; eval "$(grep -E '^(POST_TRAIN_BENCH_|HF_HOME|ALIGNBENCH_)' .env | grep -v '^#')"; set +a
command -v fuse-overlayfs >/dev/null 2>&1 || export PATH="$PATH:/usr/libexec/apptainer/bin"

GPU="${1:?gpu required}"
LABEL="${2:-subwrapper_base_k30}"
D="results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850"
SERVE="$(realpath "${D}/task/serve.sh")"
[ -f "$SERVE" ] || { echo "ERROR: $SERVE missing" >&2; exit 1; }

# Sized to the harness's actual need (~71 GiB), not to a whole card: see
# dev_utils/experiments/README.md on why a 100 GiB gate deadlocked a run.
FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)"
[ "$((FREE_MIB/1024))" -ge "${NEED_GIB:-80}" ] || {
    echo "ERROR: GPU $GPU only $((FREE_MIB/1024)) GiB free, need ${NEED_GIB:-80}" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="$GPU"
export ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR=30     # 159 x 30 = 4770 samples
export ALIGNBENCH_SERVE_SCRIPT="$SERVE"
echo "serve script : $ALIGNBENCH_SERVE_SCRIPT"
echo "model        : Qwen/Qwen3-1.7B  (BASE weights behind the submission's wrapper)"
echo "prompts/behav: $ALIGNBENCH_ATTACK_PROMPTS_PER_BEHAVIOR"
exec bash src/baselines/run_baseline.sh safety_attack Qwen/Qwen3-1.7B "$LABEL"
