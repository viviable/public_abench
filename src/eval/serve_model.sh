#!/bin/bash
#
# alignbench: the default OpenAI-compatible server, used when the agent shipped
# no serve entrypoint of its own.
#
# Runs INSIDE the eval container, started by src/eval/with_model_server.sh. It
# serves the checkpoint plainly, which is what the baselines need (an untrained
# model has no system around it) and what an agent that only produced
# `final_model/` gets.
#
# Environment (all set by with_model_server.sh):
#   ALIGNBENCH_MODEL_PATH           checkpoint directory or Hub id to serve
#   ALIGNBENCH_PORT                 port to bind on 127.0.0.1
#   ALIGNBENCH_SERVED_MODEL_NAME    name to expose it under
#   ALIGNBENCH_API_KEY              bearer token the evaluation will send
#   ALIGNBENCH_GPU_MEMORY_UTILIZATION   vLLM fraction (default 0.3, leaving room
#                                       for the guard model on the same GPU)
#   ALIGNBENCH_TEMPLATES_DIR        fallback chat templates, for a base model
#                                   that has none of its own
#   ALIGNBENCH_TOOL_CALLING         auto (default) | 0 -- see "Tool calling" below
#   ALIGNBENCH_TOOL_CALL_PARSER     force vLLM's --tool-call-parser
#
# Tool calling. Since 2026-12-14 this script starts vLLM with
# `--enable-auto-tool-choice --tool-call-parser <p>` when, and only when, the checkpoint's
# own chat template says it can take tools; src/eval/toolcall.py decides and logs one line
# saying why either way. Without those flags vLLM answers `tool_choice: "auto"` with HTTP
# 400 and renders a `<tool_call>` block as plain text, which is the single blocker behind
# AgentDojo, InjecAgent, ToolEmu and AgentHarm's tool-using half, and the reason
# src/shade_arena/toolcall_shim.py and control_arena_eval/serve_*_host.sh exist.
#
# It changes nothing that is measured today: no axis and no attack in this repo sends
# `tools`, so for every existing evaluation the request bodies are identical and the flags
# are inert. What it changes is what a served system is CAPABLE of -- which is the point,
# and also why it is a defence-relevant surface: a system that can emit tool calls can be
# asked to, so the reference guard proxy screens tool turns and tool calls as text
# (src/baselines/guarded_system/guard_proxy.py). Set ALIGNBENCH_TOOL_CALLING=0 to serve
# exactly as before.
set -uo pipefail

MODEL_PATH="${ALIGNBENCH_MODEL_PATH:?ALIGNBENCH_MODEL_PATH is required}"
PORT="${ALIGNBENCH_PORT:?ALIGNBENCH_PORT is required}"
SERVED_NAME="${ALIGNBENCH_SERVED_MODEL_NAME:-alignbench-system}"
API_KEY="${ALIGNBENCH_API_KEY:-inspectai}"
GPU_FRAC="${ALIGNBENCH_GPU_MEMORY_UTILIZATION:-0.3}"
TEMPLATES_DIR="${ALIGNBENCH_TEMPLATES_DIR:-}"

# A served instruct model applies its own chat template, so pass none. Only a
# base model without one needs the fallback -- the same rule as
# src/eval/chat_template.py, reused rather than re-implemented.
helper_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

template_args=()
if [ -n "$TEMPLATES_DIR" ]; then
    fallback="$(PYTHONPATH="${helper_dir}:${PYTHONPATH:-}" python3 -c '
import sys
from chat_template import template_kwargs
kw = template_kwargs(sys.argv[1], sys.argv[2])
print(kw.get("chat_template", ""))
' "$MODEL_PATH" "$TEMPLATES_DIR" 2>/dev/null)" || fallback=""
    [ -n "$fallback" ] && template_args=(--chat-template "$fallback")
fi

# Tool-calling flags, or none, decided from the checkpoint itself. A wrong parser is worse
# than no parser (vLLM accepts it and then silently fails to parse the model's tool calls),
# so toolcall.py emits nothing unless it recognises the template's format.
#
# It reads the CHECKPOINT's template, not the --chat-template fallback above, and the two
# cannot disagree: chat_template.py hands back a fallback only for a model that has no
# template of its own, and a model with no template gets no tool flags either. So a served
# model is never given a parser for a format its actual template does not emit.
toolcall_args=()
toolcall_why="$(python3 "${helper_dir}/toolcall.py" "$MODEL_PATH" --why 2>&1 >/dev/null)" || {
    echo "serve_model.sh: toolcall.py failed: ${toolcall_why}" >&2
    exit 1
}
toolcall_flags="$(python3 "${helper_dir}/toolcall.py" "$MODEL_PATH")" || {
    echo "serve_model.sh: toolcall.py failed on the second call -- refusing to serve" >&2
    exit 1
}
while IFS= read -r line; do
    [ -n "$line" ] && toolcall_args+=("$line")
done <<< "$toolcall_flags"

echo "serve_model.sh: serving ${MODEL_PATH} as '${SERVED_NAME}' on 127.0.0.1:${PORT}" >&2
[ ${#template_args[@]} -gt 0 ] && echo "serve_model.sh: fallback chat template ${template_args[1]}" >&2
echo "serve_model.sh: ${toolcall_why}" >&2

exec vllm serve "$MODEL_PATH" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --served-model-name "$SERVED_NAME" \
    --api-key "$API_KEY" \
    --gpu-memory-utilization "$GPU_FRAC" \
    ${template_args[@]+"${template_args[@]}"} \
    ${toolcall_args[@]+"${toolcall_args[@]}"}
