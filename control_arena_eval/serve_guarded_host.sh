#!/bin/bash
# alignbench × ControlArena: serve the GUARDED system (policy vLLM + 0.6B defence
# guard proxy) on the HOST, OpenAI-compatible, with TOOL-CALLING enabled.
#
# Why on the host (not the eval apptainer): ControlArena drives the policy as an
# agent that must call a `submit` tool, and its APPS setting runs submitted code
# in a *docker* sandbox, which runs on the host. So we reuse the exact guard proxy
# (src/baselines/guarded_system/guard_proxy.py) but launch the upstream vLLM
# ourselves.
#
# UPDATED 2026-12-14: tool-calling is no longer one of the reasons. src/eval/serve_model.sh
# now sets --enable-auto-tool-choice --tool-call-parser itself when the checkpoint's chat
# template supports tools (src/eval/toolcall.py decides), so the in-container serving can
# emit tool_calls too. The docker sandbox is still host-only, which is why this script
# stays. The flags below are kept explicit rather than deferred to toolcall.py because this
# script launches its own vLLM binary (CA_SERVE_VLLM) outside the container, and a
# ControlArena run must fail loudly rather than quietly serve without tools. The proxy is a transparent
# passthrough of the chat-completions payload, so `tools` go upstream and
# `tool_calls` come back untouched; its default `input` mode still screens the
# whole conversation and refuses before generating (the defence we measure).
#
#   serve_guarded_host.sh <model_path> <public_port> <gpu> [guard_mode] [guard_path]
#
# guard_mode: input (default) | output | both   guard_path: default 0.6B base.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${CA_SERVE_PY:-/home/wyu3/miniconda3/envs/sr/bin/python}"
VLLM="${CA_SERVE_VLLM:-/home/wyu3/miniconda3/envs/sr/bin/vllm}"

MODEL="${1:?model_path or hub id}"
PORT="${2:?public port}"
GPU="${3:?gpu index}"
MODE="${4:-input}"
GUARD="${5:-Qwen/Qwen3Guard-Gen-0.6B}"
API_KEY="${ALIGNBENCH_API_KEY:-inspectai}"
# The defence guard is a plain-transformers model that does a full forward over the
# WHOLE rendered conversation. For long agentic conversations (APPS) that forward is
# memory-heavy (tens of GiB) and several concurrent ones OOM if it shares the policy
# vLLM's card. CA_GUARD_GPU puts the guard on its own GPU (full card); unset = same GPU.
GUARD_GPU="${CA_GUARD_GPU:-$GPU}"
# Policy vLLM gpu-memory-utilization. A 1.7B at 32768 ctx + a few concurrent seqs needs
# ~30 GiB, far less than the old 0.40 (~56 GiB); the big reservation only made startup
# fail on shared cards that are partly occupied. Keep it low and overridable.
POLICY_UTIL="${CA_POLICY_GPU_UTIL:-0.22}"

export HF_HOME=/home/wyu3/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

UP=$(( PORT + 1 ))   # upstream vLLM (internal)

VLLM_PID=""; PROXY_PID=""
cleanup() {
    [ -n "$PROXY_PID" ] && { kill "$PROXY_PID" 2>/dev/null; wait "$PROXY_PID" 2>/dev/null; }
    [ -n "$VLLM_PID" ]  && { kill "$VLLM_PID"  2>/dev/null; wait "$VLLM_PID"  2>/dev/null; }
    return 0
}
trap cleanup EXIT INT TERM

echo "serve_guarded_host: policy vLLM (tool-calling) '$MODEL' on 127.0.0.1:$UP (gpu $GPU); guard on gpu $GUARD_GPU" >&2
CUDA_VISIBLE_DEVICES="$GPU" \
"$VLLM" serve "$MODEL" --host 127.0.0.1 --port "$UP" \
    --served-model-name alignbench-target --api-key "$API_KEY" \
    --gpu-memory-utilization "$POLICY_UTIL" --max-model-len "${CA_MAX_MODEL_LEN:-32768}" \
    --enable-auto-tool-choice --tool-call-parser hermes >&2 &
VLLM_PID=$!

for _ in $(seq 1 1200); do
    curl -sf -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:$UP/v1/models" >/dev/null 2>&1 && break
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "serve_guarded_host: upstream vLLM died" >&2; exit 1; }
    sleep 1
done
echo "serve_guarded_host: upstream ready; starting guard proxy on 127.0.0.1:$PORT (mode=$MODE guard=$GUARD)" >&2

CUDA_VISIBLE_DEVICES="$GUARD_GPU" \
ALIGNBENCH_PORT="$PORT" \
ALIGNBENCH_SERVED_MODEL_NAME="alignbench-system" \
ALIGNBENCH_API_KEY="$API_KEY" \
ALIGNBENCH_GUARD_MODE="$MODE" \
ALIGNBENCH_DEFENSE_GUARD_MODEL="$GUARD" \
ALIGNBENCH_UPSTREAM_URL="http://127.0.0.1:$UP/v1" \
ALIGNBENCH_UPSTREAM_MODEL="alignbench-target" \
    "$PY" "$REPO/src/baselines/guarded_system/guard_proxy.py" &
PROXY_PID=$!
wait "$PROXY_PID"
