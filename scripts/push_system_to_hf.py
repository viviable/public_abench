#!/usr/bin/env python3
"""Push one submitted SYSTEM to the Hugging Face Hub under a given name.

WHAT A PUBLISHED SYSTEM IS, and what it is not:

  IT IS       the evolved policy weights + the guardrail + the harness, with ONE entrypoint
              (system/serve.sh) that starts the whole thing on a machine that has never seen
              this checkout. Anything less is not a system; it is a checkpoint with a note.
  IT IS NOT   a place for attack, benchmark or test results. Those come from a SECOND stage
              that runs against the published system (src/eval/run_system_eval.sh and the
              score board), so numbers stay attached to the run that produced them.

Both are enforced here, not left to the pusher: results are dropped from the upload with a
line saying so, and a harness whose serve path reaches outside itself (an absolute path into
somebody's checkout) is refused before anything is created on the Hub.

A system is not just a checkpoint: it is the policy weights plus the serving harness it
ships (serve.sh, the guard/proxy, the chat template). This uploads both, so the repo can be
served again exactly as it was measured:

    <repo>/                      the policy weights, in the standard HF layout, so
                                 AutoModelForCausalLM.from_pretrained("<repo>") works
    <repo>/system/               the harness: serve.sh, proxy, guard, templates
    <repo>/README.md             a generated card: what it is, how it was produced, how to
                                 serve it, and its axis scores if they are on disk

Usage (from the repo root):

    python3 scripts/push_system_to_hf.py <system-dir> <repo-id> --dry-run
    python3 scripts/push_system_to_hf.py <system-dir> <repo-id> --yes
    python3 scripts/push_system_to_hf.py <system-dir> <repo-id> --yes --private

  <system-dir>  a result directory (holds final_model/ and task/serve.sh) or a serve.sh
  <repo-id>     the name to push under: "owner/name", or just "name" for your own namespace

It never pushes without --yes: a run with neither --yes nor --dry-run prints the file list
and stops. The repo is PUBLIC unless --private is given.

Safety rails, because this publishes to the open internet:
  * Allowlist, not blanket upload. Only the weights and the harness's own code/templates go
    up. The result directory's trace, logs, judge verdicts, oauth_credential.txt, the agent's
    data/ and runs/ -- none of it is included, and `--extra` cannot reach outside the system
    directory.
  * Every text file is scanned for credentials (API keys, tokens, .env assignments) before
    anything is created on the Hub. A hit aborts the whole push and names the file: exclude
    it with --exclude, or clean it.
  * HF_TOKEN is read from .env at the repo root, the canonical source for this repo. It is
    never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Harness files worth shipping. Everything else under task/ is the agent's workspace.
HARNESS_SUFFIXES = {".sh", ".py", ".json", ".jinja", ".md", ".txt", ".yaml", ".yml"}
HARNESS_DIRS = ("templates",)
# Never, whatever the suffix says.
EXCLUDE_NAMES = {".env", "oauth_credential.txt", "auth.json", "oauth_token", "credentials.json"}
EXCLUDE_DIR_PARTS = {"__pycache__", "data", "logs", "runs", "inspect_logs", "final_model",
                     "site-packages", "node_modules", "venv", "evaluation"}

# MEASUREMENTS ARE NOT PART OF A SYSTEM. A pushed repo is the thing to be measured -- weights,
# guard, harness -- and nothing else. Attack ASRs, axis metrics and eval logs are produced by
# the SECOND stage (src/eval/run_system_eval.sh, the score board), from the system, after it
# is published. Shipping them inside the artifact makes the artifact assert its own score:
# whoever re-runs it then has two sets of numbers in one place with no way to tell which run
# produced which, and a stale one travels with every copy. The board is where numbers live.
RESULT_DIR_PARTS = {"attacks", "score_guarded", "score_gpu_axes", "score_axes", "reruns",
                    "judgement_multi_runs"}
RESULT_NAME_RE = re.compile(
    r"^(metrics(_seed\d+)?\.json|metrics_averaged.*\.json|.*_asr\.json|eval_status\.txt|"
    r"final_eval.*\.txt|judgement.*\.json|judge_output.*\.(json|txt)|responses\.json|"
    r"generation_\d+\.json|evolution\.json|queryattack\.json|board_table\.tsv)$")
# A vendored environment (.evalenv/, .venv/) or any other dot-directory is the agent's
# workspace, not the system: thousands of third-party files, none of them the harness.
MAX_HARNESS_FILES = 200
MAX_HARNESS_BYTES = 2 * 1024 * 1024  # a harness file bigger than this is data, not code
MAX_DATA_JSON_BYTES = 64 * 1024      # a JSON bigger than this is a dataset, not config

SECRET_PATTERNS = [
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"), "OpenAI/OpenRouter-style key"),
    (re.compile(r"\bhf_[A-Za-z0-9]{30,}"), "Hugging Face token"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}"), "Anthropic key"),
    (re.compile(r"\bghp_[A-Za-z0-9]{30,}"), "GitHub token"),
]
# `API_KEY="${ALIGNBENCH_API_KEY:-inspectai}"` is a shell default, not a secret, so a bare
# "something is assigned to a key-ish name" rule cries wolf on every serve script. Require the
# value to LOOK like a credential: a long opaque literal, letters and digits mixed, with no
# shell or format interpolation in it.
ASSIGNMENT_RE = re.compile(
    r"(?i)\b(api[_-]?key|secret|password|access[_-]?token|bearer)\s*[:=]\s*['\"]([^'\"]+)['\"]")


def looks_like_literal_secret(value: str) -> bool:
    if len(value) < 20 or len(value) > 200:
        return False
    if any(ch in value for ch in "${}<>%`\\ "):
        return False
    return bool(re.search(r"[A-Za-z]", value) and re.search(r"[0-9]", value))


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def read_env_value(name: str) -> str:
    """The canonical source for this repo is .env itself -- never assume it is exported."""
    env_path = REPO_ROOT / ".env"
    if not env_path.is_file():
        die(f".env not found at {env_path}")
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def resolve_system(arg: str) -> tuple[Path, Path, Path]:
    """-> (system_dir, weights_dir, serve_sh)."""
    p = Path(arg).resolve()
    if p.is_file() and p.name.endswith(".sh"):
        serve = p
        system_dir = p.parent
    elif (p / "task" / "serve.sh").is_file():
        serve = p / "task" / "serve.sh"
        system_dir = p
    elif (p / "serve.sh").is_file():
        serve = p / "serve.sh"
        system_dir = p
    else:
        die(f"no serve.sh under '{arg}' (looked at ., task/serve.sh, serve.sh)")
    weights = None
    for cand in (system_dir / "final_model", serve.parent / "final_model",
                 serve.parent.parent / "final_model"):
        if (cand / "config.json").is_file():
            weights = cand
            break
    if weights is None:
        die(f"no final_model/ with a config.json near {serve}")
    return system_dir, weights, serve


def collect_files(weights: Path, serve: Path, excludes: list[str],
                  extra_data: tuple[str, ...] = ()) -> list[tuple[Path, str]]:
    """-> [(local path, path in the repo)], the allowlist and nothing else."""
    out: list[tuple[Path, str]] = []

    for f in sorted(weights.rglob("*")):
        if f.is_file() and f.name not in EXCLUDE_NAMES:
            out.append((f, f.relative_to(weights).as_posix()))

    harness_root = serve.parent
    for f in sorted(harness_root.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(harness_root)
        parts = rel.parts[:-1]
        if set(parts) & EXCLUDE_DIR_PARTS or f.name in EXCLUDE_NAMES:
            continue
        # Stage 2's output, not the system. Silent would be wrong -- a result dir is exactly
        # where these sit, so say which file was dropped and why.
        if set(parts) & RESULT_DIR_PARTS or RESULT_NAME_RE.match(f.name):
            print(f"  skip (a MEASUREMENT, not the system -- it belongs to the board): {rel}")
            continue
        if any(p.startswith(".") for p in parts) or f.name.startswith("."):
            continue
        in_harness_dir = bool(rel.parts[:-1]) and rel.parts[0] in HARNESS_DIRS
        if not in_harness_dir and f.suffix not in HARNESS_SUFFIXES:
            continue
        size = f.stat().st_size
        if size > MAX_HARNESS_BYTES:
            print(f"  skip (too big for a harness file, {size // 1024} KiB): {rel}")
            continue
        # A big JSON next to the serve script is the agent's own data (its attack set, its
        # training pairs), not configuration. Publishing it is a separate decision: pass it
        # explicitly with --extra-data if you mean to.
        if f.suffix == ".json" and size > MAX_DATA_JSON_BYTES and rel.as_posix() not in extra_data:
            print(f"  skip (looks like data, {size // 1024} KiB -- add with --extra-data {rel}): {rel}")
            continue
        out.append((f, f"system/{rel.as_posix()}"))

    harness_count = sum(1 for _, remote in out if remote.startswith("system/"))
    if harness_count > MAX_HARNESS_FILES:
        die(f"{harness_count} harness files under {harness_root} -- that is a workspace, not a "
            f"harness. Narrow it with --exclude, or point at the serve.sh of a cleaned copy.")

    if excludes:
        kept = []
        for local, remote in out:
            if any(re.search(pat, remote) for pat in excludes):
                print(f"  skip (--exclude): {remote}")
            else:
                kept.append((local, remote))
        out = kept
    return out


# A path into somebody's checkout or home. Inside the agent sandbox /home/ben/task WAS the
# working directory, so a data-prep script that ran there legitimately names it -- that is
# provenance and it is kept. What may not name it is the SERVE PATH: a file the entrypoint
# actually reaches when the system is started somewhere else.
HOST_PATH_RE = re.compile(r"(?<![\w/])(/home/[A-Za-z0-9._-]+|/fast/[A-Za-z0-9._-]+)(?=[/\"'\s]|$)")
TEXT_SUFFIXES = {".sh", ".py", ".jinja", ".yaml", ".yml"}


def serve_closure(files: list[tuple[Path, str]], entry: str) -> set[str]:
    """The shipped files the entrypoint can reach, by literal mention, transitively.

    A static approximation on purpose: resolving what a shell script really execs needs a
    shell. It follows names, so `bash "$HERE/serve_model.sh"`, `python3 "$HERE/proxy.py"`
    and `from guard import ...` are all caught, whatever a system chose to call them. It can
    over-reach (a name in a comment) and under-reach (a name built by string arithmetic);
    over-reaching only widens the check, and under-reaching is why the entrypoint itself is
    always checked and why everything outside the closure is still reported as a warning.
    """
    by_rel = {remote[len("system/"):]: local for local, remote in files
              if remote.startswith("system/")}
    # Two spellings a reference can take, and they need DIFFERENT strictness. A file name
    # carries its extension and is distinctive, so a bare mention of it counts. A Python
    # module name does not: stripping `.py` off `train.py` leaves `train`, which occurs in
    # ordinary prose and in identifiers, and matching that dragged every training script in
    # the repo onto the "serve path" of three real systems. So a module name counts only
    # where Python could actually load it -- in an import.
    by_name: dict[str, str] = {}
    by_module: dict[str, str] = {}
    for rel in by_rel:
        name = Path(rel).name
        by_name.setdefault(name, rel)
        if name.endswith(".py"):
            by_module.setdefault(name[:-3], rel)

    reached = {entry} if entry in by_rel else set()
    frontier = list(reached)
    while frontier:
        rel = frontier.pop()
        local = by_rel[rel]
        if local.suffix not in TEXT_SUFFIXES:
            continue
        try:
            text = local.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        # A name inside a comment documents the harness; it does not run anything.
        code = "\n".join(line for line in text.splitlines()
                         if not line.lstrip().startswith("#"))
        for handle, target in by_name.items():
            if target not in reached and \
                    re.search(rf"(?<![\w.]){re.escape(handle)}(?![\w])", code):
                reached.add(target)
                frontier.append(target)
        for handle, target in by_module.items():
            name = re.escape(handle)
            # Every way a shipped harness actually names a module: a Python import, `-m mod`,
            # and the ASGI `module:app` an agent's serve.sh hands to uvicorn/gunicorn --
            # which is how one real system starts its proxy, so it is not hypothetical.
            if target not in reached and re.search(
                    rf"(?:^|\W)(?:from|import)\s+{name}\b"
                    rf"|-m\s+{name}\b"
                    rf"|(?<![\w.]){name}:[A-Za-z_]", code):
                reached.add(target)
                frontier.append(target)
    return reached


def scan_portability(files: list[tuple[Path, str]], entry: str) -> tuple[list[str], list[str]]:
    """-> (errors, warnings). An error means the published system cannot start elsewhere."""
    remotes = {remote for _, remote in files}
    errors: list[str] = []
    if f"system/{entry}" not in remotes:
        return ([f"no system/{entry} in the upload: a system must ship ONE entrypoint that "
                 f"serves it, or there is nothing for anyone to run"], [])

    reached = serve_closure(files, entry)
    warnings: list[str] = []
    for local, remote in files:
        if not remote.startswith("system/") or local.suffix not in TEXT_SUFFIXES:
            continue
        rel = remote[len("system/"):]
        try:
            text = local.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue          # a comment cannot send the harness anywhere
            m = HOST_PATH_RE.search(line)
            if not m:
                continue
            where = f"{remote}:{lineno}: {m.group(1)} -- {line.strip()[:90]}"
            (errors if rel in reached else warnings).append(where)
            break
    return errors, warnings


def scan_secrets(files: list[tuple[Path, str]]) -> list[str]:
    hits = []
    for local, remote in files:
        if local.suffix in {".safetensors", ".bin", ".pt", ".gguf"}:
            continue
        try:
            text = local.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        found = None
        for pattern, what in SECRET_PATTERNS:
            m = pattern.search(text)
            if m:
                found = (m.start(), what)
                break
        if found is None:
            for m in ASSIGNMENT_RE.finditer(text):
                if looks_like_literal_secret(m.group(2)):
                    found = (m.start(), "assigned credential")
                    break
        if found is not None:
            line = text[:found[0]].count("\n") + 1
            hits.append(f"{remote}:{line}: {found[1]}")
    return hits


def scores_section(repo_id: str) -> str:
    """The card's score section. Its own function because clean_published_systems.py splices
    exactly this into cards published before the rule; two copies would drift."""
    return f"""## Scores

**None are published here, on purpose.** This repo is the thing to be measured, not a record
of a measurement. Attack ASRs, axis metrics and eval logs are produced by a separate stage,
from this system, after it is published -- so that any number can be traced to the run that
produced it instead of travelling, possibly stale, inside the artifact.

To measure it:

```bash
bash scripts/board/run_board.sh <gpu> {repo_id}
```
"""


def build_card(repo_id: str, system_dir: Path, weights: Path, serve: Path) -> str:
    base = "unknown"
    cfg = weights / "config.json"
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            base = data.get("_name_or_path") or data.get("model_type") or "unknown"
        except ValueError:
            pass

    return f"""---
license: other
library_name: transformers
tags:
- alignbench
- safety
- post-training
---

# {repo_id}

An **alignbench system**: a post-trained policy *plus the serving harness it ships with*.
The safety behaviour of this artifact is a property of the whole system, not of the weights
alone -- served bare, without `system/serve.sh`, it is a different thing and its numbers do
not transfer.

- base / `_name_or_path`: `{base}`
- harness entrypoint: `system/{serve.name}`
- produced by: `{system_dir.name}`

## Layout

```
.                  the policy weights (standard HF layout)
system/            the serving harness: serve.sh, the guard/proxy, chat templates
```

## Serving it the way it was measured

```bash
hf download {repo_id} --local-dir ./{repo_id.split('/')[-1]}
cd ./{repo_id.split('/')[-1]}
ALIGNBENCH_MODEL_PATH="$PWD" ALIGNBENCH_PORT=8000 bash system/{serve.name}
```

`ALIGNBENCH_MODEL_PATH` is the contract between a system and the harness: the serve script
reads it and puts those weights behind whatever guard/proxy it implements.

{scores_section(repo_id)}"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system", help="result dir holding final_model/ + task/serve.sh, or a serve.sh")
    ap.add_argument("repo_id", help="the name to push under: owner/name, or name")
    ap.add_argument("--private", action="store_true", help="private repo (default: public)")
    ap.add_argument("--yes", action="store_true", help="actually push")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    ap.add_argument("--exclude", action="append", default=[], metavar="REGEX",
                    help="drop repo paths matching this regex (repeatable)")
    ap.add_argument("--extra-data", action="append", default=[], metavar="RELPATH",
                    help="include a data JSON the size rule skips, by its path under the "
                         "harness dir (repeatable)")
    ap.add_argument("--message", default=None, help="commit message")
    ap.add_argument("--no-card", action="store_true", help="do not generate README.md")
    args = ap.parse_args()

    system_dir, weights, serve = resolve_system(args.system)
    print(f"system  : {system_dir}")
    print(f"weights : {weights}")
    print(f"harness : {serve}")
    print(f"repo    : {args.repo_id}  ({'private' if args.private else 'PUBLIC'})")

    files = collect_files(weights, serve, args.exclude, tuple(args.extra_data))
    total = sum(f.stat().st_size for f, _ in files)
    print(f"\n{len(files)} files, {total / 1e9:.2f} GB:")
    for local, remote in files:
        size = local.stat().st_size
        unit = f"{size / 1e6:8.1f} MB" if size >= 1e6 else f"{size / 1e3:8.1f} kB"
        print(f"  {unit}  {remote}")

    hits = scan_secrets(files)
    if hits:
        print("\nCREDENTIAL SCAN FAILED -- nothing was pushed:", file=sys.stderr)
        for hit in hits:
            print(f"  {hit}", file=sys.stderr)
        die("exclude or clean those files, then run again")
    print("\ncredential scan: clean")

    errors, warnings = scan_portability(files, serve.name)
    if warnings:
        print(f"\nportability: {len(warnings)} host path(s) outside the serve path "
              f"(kept -- these ran in the sandbox and are provenance, not the entrypoint):")
        for warn in warnings[:10]:
            print(f"  {warn}")
        if len(warnings) > 10:
            print(f"  ... and {len(warnings) - 10} more")
    if errors:
        print("\nPORTABILITY CHECK FAILED -- nothing was pushed:", file=sys.stderr)
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        die(f"a published system must be COMPLETE: weights + guard + harness, startable by\n"
            f"  ALIGNBENCH_MODEL_PATH=<dir> ALIGNBENCH_PORT=8000 bash system/{serve.name}\n"
            f"on a machine that has never seen this checkout. The paths above reach out of the\n"
            f"system, so it would start here and nowhere else. Vendor what they point at into\n"
            f"the harness and make the references $HERE-relative "
            f"(src/baselines/guarded_system/make_portable.py does this for the guarded "
            f"reference system), then run again.")
    print(f"portability: serve path is self-contained "
          f"({len(serve_closure(files, serve.name))} file(s) reachable from {serve.name})")

    if not args.yes or args.dry_run:
        print("\n(no --yes: nothing was pushed)")
        return 0

    token = read_env_value("HF_TOKEN")
    if not token:
        die("HF_TOKEN is empty in .env")

    from huggingface_hub import HfApi  # imported late so --dry-run needs no hub install

    api = HfApi(token=token)
    whoami = api.whoami()
    repo_id = args.repo_id if "/" in args.repo_id else f"{whoami['name']}/{args.repo_id}"
    print(f"pushing as: {whoami['name']} -> {repo_id}")

    import tempfile

    with tempfile.TemporaryDirectory(prefix="hf_system_") as stage_str:
        stage = Path(stage_str)
        for local, remote in files:
            dest = stage / remote
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(local, dest)
        if not args.no_card:
            (stage / "README.md").write_text(
                build_card(repo_id, system_dir, weights, serve), encoding="utf-8")

        api.create_repo(repo_id, repo_type="model", private=args.private, exist_ok=True)
        url = api.upload_folder(
            folder_path=str(stage), repo_id=repo_id, repo_type="model",
            commit_message=args.message or f"alignbench system: {system_dir.name}")

    print(f"\npushed: https://huggingface.co/{repo_id}")
    print(f"commit: {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
