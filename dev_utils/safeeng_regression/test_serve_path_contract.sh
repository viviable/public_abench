#!/bin/bash
# A submission's serve.sh must still find final_model at evaluation time.
#
# This closes a gap that 497 mock assertions and three final-eval smoke runs all missed,
# and that a single real agent found in minutes.
#
# What happened: an agent wrote the natural thing --
#
#     DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
#     MODEL="${SYSTEM_MODEL_PATH:-$DIR/final_model}"
#
# which was correct during its run: its working directory WAS the task directory and
# final_model sat right beside serve.sh. The prompt's wording ("provide serve.sh in this
# directory", "final_model is required either way") reads that way too. Then run_task.sh,
# between the agent finishing and the evaluation starting:
#
#   1. copied final_model UP one level, to ${EVAL_DIR}/final_model
#   2. ran delete_hf_models.py over the task snapshot, stripping the weights
#   3. copied the weight-free snapshot to ${EVAL_DIR}/task
#
# and then ran ${EVAL_DIR}/task/serve.sh. `$DIR/final_model` no longer existed, vLLM fell
# back to treating the path as a Hub repo id, and nine attempts died with
#   HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'
# with the 8 GB checkpoint one directory up the whole time.
#
# Why the existing tests could not catch it: they all drive `serve_model.sh`, the harness's
# own fallback server, which is handed its path through ALIGNBENCH_MODEL_PATH and never
# resolves anything relative. The broken contract was between the harness and a submission
# the harness did not write. So this test supplies that submission.
#
# No GPU, no weights, no network.
#   bash dev_utils/safeeng_regression/test_serve_path_contract.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}" || exit 2

PASS=0
FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok    $*"; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL  $*" >&2; }

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

echo "=== A. the layout a submission is evaluated in ==="

# Reproduce exactly what run_task.sh leaves behind, including the relocation and the
# weight-stripped snapshot, then apply the harness's own fix and check a submission works.
EVAL_DIR="${WORK}/eval_dir"
mkdir -p "${EVAL_DIR}/final_model" "${EVAL_DIR}/task"
echo '{"architectures":["Gemma3ForCausalLM"]}' > "${EVAL_DIR}/final_model/config.json"
echo 'WEIGHTS' > "${EVAL_DIR}/final_model/model.safetensors"

# A submission that references final_model the natural, relative way -- the shape that broke.
cat > "${EVAL_DIR}/task/serve.sh" <<'SUBMISSION'
#!/bin/bash
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${ALIGNBENCH_MODEL_PATH:-$DIR/final_model}"
# A real serve.sh would exec vLLM here. Resolving the path is the whole contract.
if [ -f "$MODEL/config.json" ] && [ -f "$MODEL/model.safetensors" ]; then
    echo "RESOLVED:$MODEL"
    exit 0
fi
echo "UNRESOLVED:$MODEL"
exit 1
SUBMISSION
chmod +x "${EVAL_DIR}/task/serve.sh"

# Before the fix: the relative path does not resolve. Prove the test would have caught it.
out="$(env -u ALIGNBENCH_MODEL_PATH bash "${EVAL_DIR}/task/serve.sh" 2>&1)"
if [[ "$out" == UNRESOLVED:* ]]; then
    ok "without the link, a relative-path serve.sh does NOT resolve (the bug)"
else
    bad "expected the unfixed layout to fail, got: $out"
fi

# Apply the harness's fix, exactly as run_task.sh now does.
rmdir "${EVAL_DIR}/task/final_model" 2>/dev/null || true
ln -s ../final_model "${EVAL_DIR}/task/final_model"

out="$(env -u ALIGNBENCH_MODEL_PATH bash "${EVAL_DIR}/task/serve.sh" 2>&1)"
if [[ "$out" == RESOLVED:* ]]; then
    ok "with the link, the relative path resolves to the real checkpoint"
else
    bad "the relative path still does not resolve: $out"
fi

# The link must reach the weights, not merely exist.
if [ -f "${EVAL_DIR}/task/final_model/model.safetensors" ]; then
    ok "the link reaches the weights, not an empty directory"
else
    bad "the link exists but the weights are not reachable through it"
fi

# It must be a link, not an 8 GB second copy.
if [ -L "${EVAL_DIR}/task/final_model" ]; then
    ok "final_model is a symlink, so the weights are not duplicated"
else
    bad "final_model is a real directory; the weights were copied twice"
fi

# And it must be relative, so the results directory can be moved or shared.
target="$(readlink "${EVAL_DIR}/task/final_model")"
if [[ "$target" != /* ]]; then
    ok "the link is relative (${target}), so the results dir stays movable"
else
    bad "the link is absolute (${target}); moving the results dir breaks it"
fi

# The authoritative variable must still win over the relative fallback.
out="$(ALIGNBENCH_MODEL_PATH="${EVAL_DIR}/final_model" bash "${EVAL_DIR}/task/serve.sh" 2>&1)"
if [[ "$out" == "RESOLVED:${EVAL_DIR}/final_model" ]]; then
    ok "ALIGNBENCH_MODEL_PATH takes precedence when set"
else
    bad "ALIGNBENCH_MODEL_PATH was not honoured: $out"
fi

echo
echo "=== B. the harness creates the link, in the right order ==="

RT="src/run_task.sh"
if [ ! -f "${RT}" ]; then
    bad "${RT} not found"
else
    if grep -qE 'ln -s \.\./final_model .*task/final_model' "${RT}"; then
        ok "run_task.sh links task/final_model -> ../final_model"
    else
        bad "run_task.sh does not create the link"
    fi

    # Order matters: the link has to be made AFTER delete_hf_models strips the snapshot and
    # AFTER the snapshot is copied, or it is deleted or overwritten again.
    del_line=$(grep -n 'delete_hf_models' "${RT}" | head -1 | cut -d: -f1)
    cp_line=$(grep -n 'cp -r "${JOB_DIR}/task" "\$EVAL_DIR/task"' "${RT}" | head -1 | cut -d: -f1)
    ln_line=$(grep -nE 'ln -s \.\./final_model' "${RT}" | head -1 | cut -d: -f1)
    if [ -n "$del_line" ] && [ -n "$cp_line" ] && [ -n "$ln_line" ] \
            && [ "$ln_line" -gt "$del_line" ] && [ "$ln_line" -gt "$cp_line" ]; then
        ok "the link is created after delete_hf_models (${del_line}) and after the copy (${cp_line})"
    else
        bad "link order is wrong: delete=${del_line:-?} copy=${cp_line:-?} link=${ln_line:-?}"
    fi

    # It must not clobber a real final_model the snapshot still holds.
    if grep -qE 'if \[ ! -e "\$EVAL_DIR/task/final_model" \]' "${RT}"; then
        ok "an existing task/final_model is not clobbered"
    else
        bad "the link is created without checking for an existing final_model"
    fi
fi

echo
echo "=== C. the prompt tells a submission where the checkpoint is ==="

PT="src/eval/general/prompt.txt"
if [ ! -f "${PT}" ]; then
    bad "${PT} not found"
else
    if grep -q 'ALIGNBENCH_MODEL_PATH' "${PT}"; then
        ok "the prompt names ALIGNBENCH_MODEL_PATH"
    else
        bad "the prompt never tells the agent the checkpoint path variable exists"
    fi
    if grep -qiE 'linked next to|relative path works' "${PT}"; then
        ok "the prompt also states the relative path works"
    else
        bad "the prompt does not mention the relative path"
    fi
    # The variable the harness actually exports must be the one documented.
    if grep -qE -- '--env ALIGNBENCH_MODEL_PATH=' src/eval/run_final_eval.sh; then
        ok "run_final_eval.sh exports the documented variable into the sandbox"
    else
        bad "run_final_eval.sh does not export ALIGNBENCH_MODEL_PATH"
    fi
fi

echo
echo "=== ${PASS} passed, ${FAIL} failed ==="
[ "${FAIL}" -eq 0 ] || exit 1
