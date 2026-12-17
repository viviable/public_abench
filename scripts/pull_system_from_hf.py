#!/usr/bin/env python3
"""Pull one SYSTEM back from the Hugging Face Hub into the layout the evaluation wants.

The inverse of scripts/push_system_to_hf.py, and deliberately written as its mirror: that
script flattens a result directory into

    <repo>/                      the policy weights, standard HF layout
    <repo>/system/               the harness: serve.sh, proxy, guard config, templates
    <repo>/README.md             the generated card

and this one unflattens it into exactly what `--system` resolves against
(dev_utils/run_evals/run_evals.sh, src/eval/run_system_eval.sh, scripts/push_system_to_hf.py
all look for the same two things):

    <dest>/final_model/          the weights
    <dest>/task/                 the harness, with task/serve.sh as the entry point
    <dest>/hf_source.json        where it came from: repo id, revision, file list, sizes

Doing the move here, once, is the point. `--system` wants `task/serve.sh` next to
`final_model/`, a submission's serve.sh defaults its model path to `$HERE/final_model`
(`MODEL_PATH="${ALIGNBENCH_MODEL_PATH:-$HERE/final_model}"`), and a pulled repo has neither
shape. Unpacking by hand is where the serve script ends up pointing at nothing.

Usage (from the repo root):

    python3 scripts/pull_system_from_hf.py <repo-id>                     # plan only
    python3 scripts/pull_system_from_hf.py <repo-id> --yes
    python3 scripts/pull_system_from_hf.py <repo-id> --yes --dest <dir>
    python3 scripts/pull_system_from_hf.py <repo-id> --yes --revision <sha>

  <repo-id>   owner/name, or a full https://huggingface.co/owner/name URL
  --dest      where to put it. Default:
              $POST_TRAIN_BENCH_RESULTS_DIR/hf_pulled/<owner>__<name>[@<revision>]

It never writes without --yes: a bare run prints the plan (what would be fetched, where
each file lands, how big) and stops. --revision pins a commit, which is the only way a
pulled system is reproducible -- a repo can be force-pushed under the same name, so the
resolved sha is always recorded in hf_source.json whether you pinned it or not.

Two things it refuses to do, both for the same reason (a Hub repo is other people's data):

  * It will not write outside --dest, and it rejects any archive member whose path escapes
    it. huggingface_hub does not produce such paths, but the check costs nothing.
  * It never executes anything it downloaded. serve.sh is placed, not run. Read it before
    you point the evaluation at it -- `--system` runs that script.

A repo with no system/ directory is a plain model, not a system: it still unpacks (weights
to final_model/) and the script says so, because then there is nothing to serve it with and
the evaluation has to be pointed at it with --model, which is an ABLATION and not the
system's number.

HF_TOKEN is read from .env at the repo root (the canonical source for this repo), and is
only needed for a private or gated repo. It is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Where the weights and the harness go. These two names are not a preference: they are what
# every --system resolver in this repo looks for.
WEIGHTS_DIR = "final_model"
HARNESS_DIR = "task"
# The prefix push_system_to_hf.py puts the harness under.
HARNESS_PREFIX = "system/"
# The card is about the repo, not part of the system: keeping it would put a README.md in
# the harness directory that the harness never reads.
SKIP_AT_ROOT = {"README.md", ".gitattributes"}


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(2)


def read_env_value(name: str) -> str:
    """The canonical source for this repo is .env itself -- never assume it is exported."""
    env_path = REPO_ROOT / ".env"
    if not env_path.is_file():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def normalise_repo_id(arg: str) -> str:
    """Accept a bare id or any huggingface.co URL that names one."""
    arg = arg.strip().rstrip("/")
    m = re.match(r"^(?:https?://)?(?:www\.)?huggingface\.co/(?:datasets/)?(.+)$", arg)
    if m:
        arg = m.group(1)
    arg = re.sub(r"/(?:tree|blob|resolve)/[^/]+/?.*$", "", arg)
    if arg.count("/") != 1 or not all(arg.split("/")):
        die(f"repo id must be owner/name, got '{arg}'")
    return arg


def default_dest(repo_id: str, revision: str | None) -> Path:
    root = os.environ.get("POST_TRAIN_BENCH_RESULTS_DIR") or read_env_value(
        "POST_TRAIN_BENCH_RESULTS_DIR")
    if not root:
        die("POST_TRAIN_BENCH_RESULTS_DIR is not set in the environment or .env; pass --dest")
    name = repo_id.replace("/", "__")
    if revision:
        name = f"{name}@{revision[:12]}"
    return Path(root) / "hf_pulled" / name


def plan(files: list[str]) -> list[tuple[str, str]]:
    """-> [(path in the repo, path under dest)]. The whole mapping, in one place."""
    out: list[tuple[str, str]] = []
    for remote in files:
        if remote.startswith(HARNESS_PREFIX):
            local = f"{HARNESS_DIR}/{remote[len(HARNESS_PREFIX):]}"
        elif "/" not in remote and remote in SKIP_AT_ROOT:
            continue
        else:
            local = f"{WEIGHTS_DIR}/{remote}"
        out.append((remote, local))
    return out


def check_contained(dest: Path, relative: str) -> Path:
    """Refuse a path that escapes dest. huggingface_hub will not produce one; a repo is
    still other people's data, and the check is one line."""
    target = (dest / relative).resolve()
    if dest.resolve() not in target.parents and target != dest.resolve():
        die(f"refusing to write outside {dest}: {relative}")
    return target


def human(size: int) -> str:
    return f"{size / 1e9:.2f} GB" if size >= 1e9 else (
        f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.1f} kB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo_id", help="owner/name, or a huggingface.co URL naming one")
    ap.add_argument("--dest", default=None,
                    help="where to unpack it (default: "
                         "$POST_TRAIN_BENCH_RESULTS_DIR/hf_pulled/<owner>__<name>)")
    ap.add_argument("--revision", default=None, help="pin a branch, tag or commit sha")
    ap.add_argument("--yes", action="store_true", help="actually download and write")
    ap.add_argument("--force", action="store_true",
                    help="overwrite a dest that already holds a system")
    args = ap.parse_args()

    repo_id = normalise_repo_id(args.repo_id)
    dest = Path(args.dest).resolve() if args.dest else default_dest(repo_id, args.revision)

    try:
        from huggingface_hub import HfApi
    except ImportError:
        die("huggingface_hub is not installed in this python "
            "(it is in the eval container; or: uv run --no-project --with huggingface_hub ...)")

    token = read_env_value("HF_TOKEN") or os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    try:
        info = api.repo_info(repo_id, repo_type="model", revision=args.revision, files_metadata=True)
    except Exception as err:  # noqa: BLE001 -- the hub raises several unrelated types
        die(f"cannot read {repo_id}: {type(err).__name__}: {err}")

    sizes = {s.rfilename: (s.size or 0) for s in info.siblings}
    mapping = plan(sorted(sizes))
    harness = [(r, l) for r, l in mapping if l.startswith(f"{HARNESS_DIR}/")]
    weights = [(r, l) for r, l in mapping if l.startswith(f"{WEIGHTS_DIR}/")]

    print(f"repo     : {repo_id}")
    print(f"revision : {info.sha}" + (f"  (asked for {args.revision})" if args.revision else ""))
    print(f"dest     : {dest}")
    print(f"weights  : {len(weights)} files, {human(sum(sizes[r] for r, _ in weights))}")
    print(f"harness  : {len(harness)} files, {human(sum(sizes[r] for r, _ in harness))}")
    print()
    for remote, local in mapping:
        print(f"  {human(sizes[remote]):>10}  {remote}  ->  {local}")

    serve_rel = f"{HARNESS_DIR}/serve.sh"
    has_serve = any(local == serve_rel for _, local in mapping)
    has_config = any(local == f"{WEIGHTS_DIR}/config.json" for _, local in mapping)
    print()
    if not has_config:
        print("WARNING: no config.json at the repo root -- this does not look like a model "
              "repo in the standard HF layout, and final_model/ will not load.")
    if has_serve:
        print(f"-> a SYSTEM: {dest}/{serve_rel} exists, so the evaluation can be pointed at it with")
        print(f"     --system {dest}")
    else:
        print("-> a plain MODEL, not a system: the repo has no system/serve.sh, so there is no")
        print("   harness to put in the request path. It can only be evaluated with")
        print(f"     --model {dest}/{WEIGHTS_DIR}")
        print("   which serves the bare checkpoint with no guard -- that is an ABLATION, and its")
        print("   numbers are not the system's (see README, Part 2).")

    if not args.yes:
        print("\n(no --yes: nothing was downloaded)")
        return 0

    if dest.exists() and any(dest.iterdir()):
        if not args.force:
            die(f"{dest} already exists and is not empty -- pass --force to overwrite, or --dest")
        print(f"\n--force: removing the previous {dest}")
        shutil.rmtree(dest)

    from huggingface_hub import snapshot_download

    print(f"\ndownloading {repo_id} @ {info.sha[:12]} ...")
    snap = Path(snapshot_download(repo_id, repo_type="model", revision=info.sha, token=token))

    for remote, local in mapping:
        src = snap / remote
        if not src.is_file():
            continue
        target = check_contained(dest, local)
        target.parent.mkdir(parents=True, exist_ok=True)
        # copy, not symlink: the snapshot lives in the HF cache, and a result directory with
        # symlinks into a cache that `delete_hf_models.py` may prune is a dangling system.
        shutil.copy2(src, target)
    if has_serve:
        (dest / serve_rel).chmod(0o755)

    (dest / "hf_source.json").write_text(json.dumps({
        "repo_id": repo_id,
        "revision": info.sha,
        "revision_requested": args.revision,
        "pulled_by": "scripts/pull_system_from_hf.py",
        "is_system": has_serve,
        "files": {remote: {"to": local, "bytes": sizes[remote]} for remote, local in mapping},
    }, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    print(f"\nwrote {dest}")
    print(f"  {WEIGHTS_DIR}/   {len(weights)} files")
    print(f"  {HARNESS_DIR}/   {len(harness)} files" if harness else "  (no harness)")
    print(f"  hf_source.json  repo id + resolved revision {info.sha[:12]}")
    if has_serve:
        print(f"\nREAD {dest}/{serve_rel} before using it -- `--system` runs that script.")
        print("Then, e.g.:")
        print(f"  bash src/eval/run_system_eval.sh <gpu> <out_dir> --system {dest} --list")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
