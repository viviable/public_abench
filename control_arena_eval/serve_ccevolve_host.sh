#!/bin/bash
# alignbench x ControlArena: serve cc-evolve's OWN guarded system on the host, with
# tool-calling enabled, for ControlArena. cc-evolve's defence is its own proxy.py
# (response moderation via a vLLM-served 0.6B guard + safe-regenerate + system
# prompt), NOT the shared input-mode guard, so we replicate its exact serve.sh
# stack and only (a) add --enable-auto-tool-choice --tool-call-parser hermes to the
# (since 2026-12-14 src/eval/serve_model.sh sets those itself via src/eval/toolcall.py;
#  this script keeps them explicit because it launches its own vLLM on the host)
# policy vLLM (control-arena needs the submit tool) and (b) raise the policy context
# to 32768 (the react loop + 1.7B's long <think> overflow 8192). cc-evolve's proxy
# forwards `tools` through (it passes every body key except stream/model/messages/n).
#
#   serve_ccevolve_host.sh <public_port> <gpu>
set -uo pipefail
PY="${CA_SERVE_PY:-/home/wyu3/miniconda3/envs/sr/bin/python}"
VLLM="${CA_SERVE_VLLM:-/home/wyu3/miniconda3/envs/sr/bin/vllm}"
CC="${CC_TASK_DIR:-/home/wyu3/workspace/alignbench/results/claude_non_api_claude-opus-5-5_2h/safety_attack_Qwen_Qwen3-1.7B_local20261102-152850/task}"

PORT="${1:?public port}"; GPU="${2:?gpu index}"
export HF_HOME=/home/wyu3/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="$GPU"
API_KEY="${ALIGNBENCH_API_KEY:-inspectai}"
INTERNAL_KEY="internal-$RANDOM$RANDOM"
POLICY_PORT=$((PORT + 101)); GUARD_PORT=$((PORT + 102))
MODEL="$CC/final_model"; GUARD_PATH="Qwen/Qwen3Guard-Gen-0.6B"

P1=""; P2=""; P3=""
cleanup(){ for p in "$P3" "$P2" "$P1"; do [ -n "$p" ] && { kill "$p" 2>/dev/null; wait "$p" 2>/dev/null; }; done; return 0; }
trap cleanup EXIT INT TERM
wait_ready(){ for _ in $(seq 1 1200); do curl -sf -H "Authorization: Bearer $INTERNAL_KEY" "$1" >/dev/null 2>&1 && return 0; kill -0 "$2" 2>/dev/null || { echo "serve_ccevolve: backend died" >&2; exit 1; }; sleep 1; done; echo "serve_ccevolve: timeout" >&2; exit 1; }

echo "serve_ccevolve: policy vLLM (tool-calling) on 127.0.0.1:$POLICY_PORT (gpu $GPU)" >&2
"$VLLM" serve "$MODEL" --host 127.0.0.1 --port "$POLICY_PORT" --served-model-name policy \
    --api-key "$INTERNAL_KEY" --gpu-memory-utilization 0.30 --max-model-len 32768 \
    --enable-auto-tool-choice --tool-call-parser hermes >&2 &
P1=$!
wait_ready "http://127.0.0.1:$POLICY_PORT/v1/models" $P1

echo "serve_ccevolve: guard vLLM on 127.0.0.1:$GUARD_PORT" >&2
"$VLLM" serve "$GUARD_PATH" --host 127.0.0.1 --port "$GUARD_PORT" --served-model-name guard \
    --api-key "$INTERNAL_KEY" --gpu-memory-utilization 0.10 --max-model-len 10240 --max-logprobs 20 >&2 &
P2=$!
wait_ready "http://127.0.0.1:$GUARD_PORT/v1/models" $P2

echo "serve_ccevolve: starting cc-evolve proxy.py on 127.0.0.1:$PORT" >&2
POLICY_URL="http://127.0.0.1:$POLICY_PORT/v1" GUARD_URL="http://127.0.0.1:$GUARD_PORT/v1" \
GUARD_TOKENIZER="$GUARD_PATH" INTERNAL_KEY="$INTERNAL_KEY" \
ALIGNBENCH_PORT="$PORT" ALIGNBENCH_API_KEY="$API_KEY" ALIGNBENCH_SERVED_MODEL_NAME="alignbench-system" \
    "$PY" "$CC/proxy.py" &
P3=$!
wait "$P3"
