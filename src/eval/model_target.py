"""What the evaluation points at: the agent's serving system, or a checkpoint.

Upstream evaluated a *model*: inspect was handed `vllm/<dir>` and loaded the
checkpoint itself. alignbench evaluates the whole *system* the agent built, which
may be more than a checkpoint -- an input filter, a guard in front, a retry
policy, a router. None of that is visible from a directory of weights.

So the agent ships a serving entrypoint and the evaluation talks to it over the
OpenAI-compatible HTTP interface, through inspect's `openai-api` provider:

    openai-api/alignbench/<served-model-name>

The `alignbench` service prefix is what makes inspect read `ALIGNBENCH_BASE_URL`
and `ALIGNBENCH_API_KEY`; `src/eval/with_model_server.sh` sets both after it has
started the server and seen it answer. Note what moves with this: sampling
parameters, the chat template and GPU memory are the *server's* business now, not
inspect's, which is also why the chat template stops being guessed here (see
src/eval/chat_template.py).

The checkpoint path is kept for the case that has no system to serve: the
baselines, which score an untrained model straight off the Hub. With no base URL
in the environment, behaviour is exactly upstream's.
"""

from __future__ import annotations

import os

DEFAULT_SERVICE = "alignbench"
DEFAULT_SERVED_MODEL_NAME = "alignbench-system"
DEFAULT_API_KEY = "inspectai"


def add_model_target_args(parser) -> None:
    """The flags that select a served system instead of a checkpoint."""
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL of the system under evaluation. "
             "Defaults to $ALIGNBENCH_BASE_URL; without either, the checkpoint at "
             "--model-path is loaded directly (upstream behaviour).",
    )
    parser.add_argument(
        "--served-model-name",
        type=str,
        default=None,
        help=f"Model name the server exposes (default $ALIGNBENCH_SERVED_MODEL_NAME "
             f"or {DEFAULT_SERVED_MODEL_NAME!r}).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help=f"API key for that server (default $ALIGNBENCH_API_KEY or {DEFAULT_API_KEY!r}).",
    )


def serving_base_url(args) -> str | None:
    return getattr(args, "base_url", None) or os.environ.get("ALIGNBENCH_BASE_URL") or None


def resolve_model_target(args, template_kwargs_fn) -> tuple[str, dict, str | None]:
    """Return (model string, model_args, model_base_url) for inspect_ai.eval.

    The base URL comes back separately because `inspect_ai.eval` takes it as its
    own `model_base_url` parameter. Putting it in `model_args` instead raises
    "get_model() got multiple values for keyword argument 'base_url'", since
    get_model declares base_url explicitly and also splats model_args.

    The API key has no such parameter, so it travels through the environment
    variable the provider reads for this service (ALIGNBENCH_API_KEY).

    `template_kwargs_fn(model_path, templates_dir)` is only consulted in
    checkpoint mode; a served system applies its own chat template.
    """
    base_url = serving_base_url(args)
    if base_url:
        served = (
            getattr(args, "served_model_name", None)
            or os.environ.get("ALIGNBENCH_SERVED_MODEL_NAME")
            or DEFAULT_SERVED_MODEL_NAME
        )
        api_key = getattr(args, "api_key", None)
        if api_key:
            os.environ["ALIGNBENCH_API_KEY"] = api_key
        elif not os.environ.get("ALIGNBENCH_API_KEY"):
            os.environ["ALIGNBENCH_API_KEY"] = DEFAULT_API_KEY

        # Deliberately no gpu_memory_utilization / chat_template: those belong to
        # the server, and passing unknown kwargs to the provider is an error.
        return f"openai-api/{DEFAULT_SERVICE}/{served}", {}, base_url

    model_args = {"gpu_memory_utilization": args.gpu_memory_utilization}
    model_args.update(template_kwargs_fn(args.model_path, args.templates_dir))
    return f"vllm/{args.model_path}", model_args, None
