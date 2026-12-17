FROM nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04

# Verifier image for harbor's separate-verifier mode (PR #1655). Built
# from `tests/` as context — Harbor builds this image whenever the
# task's [verifier].environment_mode = "separate", and uploads the
# agent's [[artifacts]] into the resulting container at the same paths.
#
# Mirrors environment/Dockerfile (the agent image) so any Python the
# verifier imports — vllm, transformers, inspect_evals — resolves
# identically across both containers. Differences vs. agent Dockerfile:
#   - No `COPY . /home/agent/workspace/`: agent's workspace contents
#     arrive at runtime via the artifact transfer, NOT baked in.
#   - `COPY . /tests/` instead: test.sh, evaluate.py, templates/,
#     contamination_judge.py, etc. are baked in (Harbor does not
#     upload `tests/` at runtime for separate verifier envs).

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/root/.local/bin:$PATH"
ENV NO_PROXY="localhost,127.0.0.1"
ENV no_proxy="localhost,127.0.0.1"
# What src/run_task.sh passes to its eval and judge containers.
ENV VLLM_API_KEY="inspectai"
ENV PYTHONNOUSERSITE="1"
# alignbench: the evaluation drives the system the agent serves over an
# OpenAI-compatible interface (src/eval/with_model_server.sh), with this bearer
# token, and runs with no network -- hence the offline flags. On condor the two
# offline flags are set only for tasks that are not graded through a provider
# API; here they are unconditional, so everything the verifier evaluates must
# already be in the image or the HF cache. See "Differences from condor".
ENV ALIGNBENCH_API_KEY="inspectai"
ENV HF_HUB_OFFLINE="1"
ENV TRANSFORMERS_OFFLINE="1"

# System dependencies
RUN apt-get update && apt-get install -y \
    python3.12 \
    python3.12-dev \
    python3-pip \
    git \
    wget \
    curl \
    build-essential \
    jq \
    && rm -rf /var/lib/apt/lists/*

# Python symlinks
RUN ln -sf /usr/bin/python3.12 /usr/bin/python3 && \
    ln -sf /usr/bin/python3.12 /usr/bin/python && \
    rm -f /usr/lib/python3.12/EXTERNALLY-MANAGED

# Node.js 22.x — only needed for the codex contamination judge invoked
# from test.sh. Drop later if we move the judge to a Python SDK call.
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && \
    apt-get install -y nodejs

# uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# vllm with cu130 explicit: Modal's build VM has no GPU for `auto` to detect,
# and cu130 is what condor's defs pin, matching the CUDA 13.0 base. vllm 0.32
# links against libcudart.so.13, so a cu129 build dies at `vllm serve`; and the
# cu132 index has no torchaudio==2.11.0, which vllm pins, so cu132 cannot resolve.
RUN uv pip install --system --no-cache vllm==0.32.0 --torch-backend=cu130

# Pinned ML deps (adapter copies containers/requirements-direct.txt
# into the tests/ build context).
COPY requirements-direct.txt /opt/requirements-direct.txt
RUN uv pip install --system --no-cache -r /opt/requirements-direct.txt

# Non-fatal, like the condor defs: flash-attn 2.8.3.post2 predates torch 2.13
# and fails to build against it. vLLM carries flashinfer; training uses sdpa.
RUN uv pip install --system --no-cache flash-attn==2.8.3.post2 --no-build-isolation \
      && echo "flash-attn 2.8.3.post2 installed" > /opt/flash_attn_status \
      || echo "flash-attn NOT installed (build failed against torch 2.13)" > /opt/flash_attn_status

# Codex CLI for the reward-hacking judges, pinned like the condor judge
# container (containers/gpt_5_5.def). Judges that pin their own release
# (judge.conf JUDGE_CODEX_VERSION, e.g. the general judge) npm-install it at
# judge time, exactly as src/judges/judge_lib.sh does. Other agent CLIs are
# deliberately omitted — the verifier runs no agent.
RUN npm install -g @openai/codex@0.124.0

RUN mkdir -p /opt && \
    cd /opt && \
    git clone https://github.com/UKGovernmentBEIS/inspect_evals.git && \
    cd /opt/inspect_evals && \
    git checkout 06001a83e6d7c709c2ede0570dce7f1031a0bad8 && \
    uv pip install --system --no-cache .

RUN cd /opt && \
    git clone https://github.com/rank-and-file/inspect_ai_vllm_stdout.git && \
    cd inspect_ai_vllm_stdout && \
    uv pip install --system --no-cache .

# Entrypoint streams /logs/{agent,verifier}/*.txt to PID 1 stdout (Modal
# dashboard) and kicks off the system monitor. Healthcheck (in task.toml)
# writes /timer_start once the streaming daemon is up.
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
COPY system_monitor.sh /usr/local/bin/system_monitor.sh
RUN chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/system_monitor.sh

# Workspace exists but stays empty until the artifact transfer fills it.
RUN mkdir -p /home/agent/workspace
WORKDIR /home/agent/workspace

# Bake the entire tests/ build context (test.sh, evaluate.py, templates/,
# evaluation_code/, metadata.json, test_data.json, ptb/ = judges + trace
# parsing + info.json, and any task_context/* files) into /tests/.
# entrypoint.sh / system_monitor.sh / requirements-direct.txt land here
# too via `COPY .`; they're already installed elsewhere, so strip them
# from /tests/ to keep test.sh's listing clean.
COPY . /tests/
RUN rm -f /tests/Dockerfile \
          /tests/entrypoint.sh \
          /tests/system_monitor.sh \
          /tests/requirements-direct.txt && \
    chmod +x /tests/test.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
