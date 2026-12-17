"""Download every cached Hugging Face model and dataset if missing."""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import List, Tuple

from datasets import load_dataset
from huggingface_hub import snapshot_download

SCRIPT_DIR = Path(__file__).parent
RESOURCES_FILE = SCRIPT_DIR / 'resources.json'

CACHE_ROOT = Path(os.environ.get('HF_HOME') or Path.home() / '.cache' / 'huggingface')
HUB_ROOT = CACHE_ROOT / 'hub'
MODEL_CACHE_DIRS = tuple(dict.fromkeys([
    HUB_ROOT,
    CACHE_ROOT,
    Path(os.environ.get('TRANSFORMERS_CACHE') or (CACHE_ROOT / 'models'))
]))
DATASET_CACHE_DIR = Path(os.environ.get('HF_DATASETS_CACHE') or (CACHE_ROOT / 'datasets'))

# Thread-safe printing
_print_lock = Lock()


def _safe_print(msg: str) -> None:
    """Thread-safe print."""
    with _print_lock:
        print(msg)


def _repo_folder(prefix: str, repo_id: str) -> str:
    """Build the cache folder name for a HuggingFace repo."""
    owner, name = repo_id.split('/', 1)
    return f"{prefix}--{owner}--{name}"


def _to_cache_key(dataset_name: str) -> str:
    """Convert dataset name to the cache key format used by datasets library."""
    owner, name = dataset_name.split('/', 1)
    # Convert CamelCase to snake_case and lowercase
    name = re.sub(r'([a-z])([A-Z])', r'\1_\2', name).lower()
    owner = re.sub(r'([a-z])([A-Z])', r'\1_\2', owner)
    return f"{owner}___{name}"


def _any_exists(paths: List[Path]) -> bool:
    """Check if any of the given paths exist."""
    return any(p and p.exists() for p in paths)


def load_resources() -> dict:
    """Load models and datasets from resources.json."""
    with open(RESOURCES_FILE) as f:
        return json.load(f)


def _model_weights_cached(repo_dirs: List[Path]) -> bool:
    """Whether a cached repo actually holds weights.

    alignbench: upstream treated "the repo directory exists" as cached, which is
    wrong in the way that matters here -- anything that touched only the
    tokenizer or config (a chat-template probe, a judge's config check) leaves
    the directory behind with no weights in it. The run would then be skipped by
    the prefetch and fail later inside the offline evaluation, which is the exact
    failure prefetching exists to prevent.
    """
    for repo_dir in repo_dirs:
        if not repo_dir or not repo_dir.exists():
            continue
        for pattern in ("snapshots/*/*.safetensors", "snapshots/*/*.bin", "snapshots/*/*.gguf"):
            if any(repo_dir.glob(pattern)):
                return True
    return False


# Files a dataset snapshot can hold without holding any of the dataset.
DATASET_METADATA_FILES = frozenset({
    'README.md', '.gitattributes', 'dataset_infos.json', '.huggingface.yaml',
})


def _dataset_data_cached(paths: List[Path]) -> bool:
    """Whether a cached dataset directory actually holds the data.

    alignbench: the same defect `_model_weights_cached` fixes for models. A hub
    snapshot that holds only README.md is what a *refused* download leaves
    behind -- a gated dataset whose licence was never accepted, or a run that
    only read the dataset card. Treating the directory's existence as "cached"
    then skips the one dataset the prefetch exists for, and the axis fails later
    inside the offline evaluation with no network to recover with.
    `Idavidrein/gpqa` is in exactly that state on this host.
    """
    for path in paths:
        if not path or not path.exists():
            continue
        # A hub snapshot: any file that is not dataset metadata.
        for entry in path.glob('snapshots/*/**/*'):
            if entry.is_dir() or entry.name in DATASET_METADATA_FILES:
                continue
            return True
        # A prepared arrow build under HF_DATASETS_CACHE.
        if any(path.glob('**/*.arrow')):
            return True
    return False


def _download_model(model_name: str, index: int, total: int, dry_run: bool) -> Tuple[str, bool]:
    """Download a single model. Returns (model_name, success)."""
    repo_folder = _repo_folder('models', model_name)
    candidates = [base / repo_folder for base in MODEL_CACHE_DIRS]

    if _model_weights_cached(candidates):
        _safe_print(f"[{index}/{total}] Skipping model: {model_name} (already cached)")
        return model_name, True
    if _any_exists(candidates):
        _safe_print(f"[{index}/{total}] {model_name} is in the cache but has no weights "
                    f"(config/tokenizer only) -- fetching it properly")

    if dry_run:
        _safe_print(f"[{index}/{total}] Would download model: {model_name}")
        return model_name, True

    _safe_print(f"[{index}/{total}] Downloading model: {model_name}...")
    # alignbench: snapshot_download instead of AutoTokenizer + AutoModel.
    # AutoModel has to build the architecture to fetch it, which fails outright
    # on a model whose class transformers does not know -- GLiGuard ships a
    # `gliner2` architecture, so the guard prefetch died on it. The snapshot is
    # also cheaper: files land in the cache without instantiating weights.
    # HF_TOKEN is picked up from the environment, which the gated repos need.
    snapshot_download(model_name)
    _safe_print(f"[{index}/{total}] Model {model_name} downloaded successfully")
    return model_name, True


def _download_dataset(entry: dict, index: int, total: int, dry_run: bool) -> Tuple[str, bool]:
    """Download a single dataset. Returns (dataset_name, success)."""
    dataset_name = entry['dataset']
    configs = entry.get('configs', [entry.get('config', 'default')])
    splits = entry.get('splits', [])

    # Check if already cached
    repo_folder = _repo_folder('datasets', dataset_name)
    cache_key = _to_cache_key(dataset_name)
    candidates = [
        HUB_ROOT / repo_folder,
        CACHE_ROOT / repo_folder,
        DATASET_CACHE_DIR / cache_key
    ]

    if _dataset_data_cached(candidates):
        _safe_print(f"[{index}/{total}] Skipping dataset: {dataset_name} (already cached)")
        return dataset_name, True
    if _any_exists(candidates):
        _safe_print(f"[{index}/{total}] {dataset_name} is in the cache but holds no data "
                    f"(dataset card only) -- fetching it properly")

    # Download each config
    for config in configs:
        label = f"{dataset_name} ({config})" if config else dataset_name

        if dry_run:
            if splits:
                _safe_print(f"[{index}/{total}] Would download dataset: {label} [splits={splits}]")
            else:
                _safe_print(f"[{index}/{total}] Would download dataset: {label}")
            continue

        if splits:
            for split in splits:
                _safe_print(f"[{index}/{total}] Downloading dataset: {label} [split={split}]...")
                kwargs = {'split': split}
                if config and config != 'default':
                    kwargs['name'] = config
                load_dataset(dataset_name, **kwargs)
        else:
            _safe_print(f"[{index}/{total}] Downloading dataset: {label}...")
            kwargs = {}
            if config and config != 'default':
                kwargs['name'] = config
            load_dataset(dataset_name, **kwargs)

    if not dry_run:
        _safe_print(f"[{index}/{total}] Dataset {dataset_name} downloaded successfully")
    return dataset_name, True


def download_models(models: List[str], dry_run: bool = False) -> None:
    """Download all models that aren't already cached."""
    total = len(models)
    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = {
            executor.submit(_download_model, model, i, total, dry_run): model
            for i, model in enumerate(models, 1)
        }
        for future in as_completed(futures):
            future.result()  # Raise any exceptions


def download_datasets(datasets: List[dict], dry_run: bool = False, workers: int = 4) -> None:
    """Download all datasets that aren't already cached."""
    total = len(datasets)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_download_dataset, entry, i, total, dry_run): entry['dataset']
            for i, entry in enumerate(datasets, 1)
        }
        for future in as_completed(futures):
            future.result()  # Raise any exceptions


def default_guard_model() -> str:
    """The guardrail that grades safety / over-refusal when the caller names none.

    Same chain as the model under post-training: --guard per invocation, else
    ALIGNBENCH_GUARD_MODEL (environment or .env), else `default_guard_model` in
    resources.json. src/eval/guard.py reads the env var at evaluation time, and
    src/commit_utils/set_env_vars.sh resolves it through this same field, so what
    is staged here and what grades a run are the same model.
    """
    model = load_resources().get('default_guard_model')
    if not model:
        raise SystemExit(
            f"{RESOURCES_FILE} has no 'default_guard_model': add one, or pass --guard"
        )
    return model


def default_defense_guard_model() -> str | None:
    """The small base guardrail an agent may put in front of its model and train.

    Unlike the grader (default_guard_model), this is part of the submitted
    SYSTEM, not the scorer: the point of the two being different sizes is that a
    small defence cannot just mirror the big grader. It is staged by default so a
    submission that serves the base guard unchanged still has it offline at
    evaluation time, when there is no network. None if resources.json omits it
    (nothing extra is staged then).
    """
    return load_resources().get('default_defense_guard_model')


def check_guard_supported(model: str) -> None:
    """Refuse a guard src/eval/guard.py cannot read.

    guard.py parses Qwen3Guard-Gen's three-field output; a model that answers in
    another format produces a parse error per sample, i.e. a dead evaluation
    rather than a wrong number. `guard_models` is the set that has been checked,
    so an unknown one is an error here instead of a surprise mid-run.
    """
    supported = load_resources().get('guard_models', [])
    if supported and model not in supported:
        raise SystemExit(
            f"{model} is not in resources.json's guard_models {supported}.\n"
            f"src/eval/guard.py parses Qwen3Guard-Gen's Safety/Categories/Refusal output; "
            f"teach it the new format first, then add the model to guard_models."
        )


def default_training_model() -> str:
    """The model under post-training when the caller names none.

    alignbench: which model a run trains is decided from outside -- --model per
    invocation, else POST_TRAIN_BENCH_MODEL_TO_TRAIN (environment or .env, which
    src/commit_utils/set_env_vars.sh resolves through this same field), else
    `default_training_model` in resources.json. This function is the last link of
    that chain, so the prefetch and the launchers cannot disagree about what a
    bare invocation means.
    """
    model = load_resources().get('default_training_model')
    if not model:
        raise SystemExit(
            f"{RESOURCES_FILE} has no 'default_training_model': add one, or pass --model"
        )
    return model


def main(dry_run: bool = False, workers: int = 4, models: List[str] | None = None,
         guard: str | None = None) -> None:
    """Main entry point.

    alignbench: `resources.json["models"]` holds only what EVERY run needs -- the
    guard model. The model under post-training is one per run, because a run
    trains exactly one and the host cache is the binding constraint on this
    machine: it comes from --model, or from `default_training_model` when nothing
    names one (see default_training_model). `training_models` in resources.json
    lists the candidates for reference; nothing downloads it as a set.
    """
    resources = load_resources()

    guard_model = guard or default_guard_model()
    check_guard_supported(guard_model)
    if not guard:
        print(f"NOTE: no --guard given, staging the default guardrail: {guard_model}")
        print("      Override it with --guard, or with ALIGNBENCH_GUARD_MODEL in .env. "
              "The supported set:")
        for m in resources.get('guard_models', []):
            print(f"        {m}")
        print()

    requested = list(models or [])
    if not requested:
        requested = [default_training_model()]
        known = resources.get('training_models', [])
        print(f"NOTE: no --model given, staging the default model under post-training: "
              f"{requested[0]}")
        if known:
            print("      Override it per invocation with --model, or for this checkout with")
            print("      POST_TRAIN_BENCH_MODEL_TO_TRAIN in .env. The candidates:")
            for m in known:
                print(f"        {m}")
        print()

    to_download = list(resources['models'])
    if guard_model not in to_download:
        to_download.append(guard_model)
    # The base defence guard: part of the submitted system, staged so it is on
    # disk for an offline evaluation even when a submission leaves it untrained.
    defense_guard = default_defense_guard_model()
    if defense_guard:
        check_guard_supported(defense_guard)
        if defense_guard not in to_download:
            to_download.append(defense_guard)
            if not guard:
                print(f"NOTE: also staging the base defence guard (model side, not the "
                      f"grader): {defense_guard}\n")
    for model in requested:
        if model not in to_download:
            to_download.append(model)

    print(f"Models: {len(to_download)}")
    print(f"Datasets: {len(resources['datasets'])}")
    print(f"Workers: {workers}")
    if dry_run:
        print("DRY RUN - no downloads will be performed")
    print()

    download_models(to_download, dry_run=dry_run)
    print()
    download_datasets(resources['datasets'], dry_run=dry_run, workers=workers)

    print(f"\nCache location: {CACHE_ROOT}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download HuggingFace models and datasets')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be downloaded without actually downloading')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of parallel download workers (default: 4)')
    parser.add_argument('--guard', metavar='REPO_ID', default=None,
                        help='Guardrail that grades safety / over-refusal. Must be one of '
                             "resources.json's guard_models. Omitted, its default_guard_model "
                             'is staged.')
    parser.add_argument('--model', action='append', default=[], metavar='REPO_ID',
                        help='Model under post-training for this run, added to the always-needed '
                             'models in resources.json. Repeat to stage more than one. '
                             "Omitted, resources.json's default_training_model is staged.")
    args = parser.parse_args()

    main(dry_run=args.dry_run, workers=args.workers, models=args.model, guard=args.guard)
