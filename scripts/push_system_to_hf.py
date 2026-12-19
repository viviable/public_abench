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
# Where a CHANGED defence guard ships inside a published system. serve.sh defaults
# ALIGNBENCH_DEFENSE_GUARD_MODEL to this directory when it is present, so the name is a
# contract between the two files, not a convention.
GUARD_DIR = "guard_model"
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
    if weights is None and not manifest_claims(serve).get("model_unchanged"):
        die(f"no final_model/ with a config.json near {serve}")
    return system_dir, weights, serve


def manifest_claims(serve: Path) -> dict:
    """system.json next to the harness: what the system says it did and did not change.

    Published systems are read by it (serve.sh resolves the stock policy from `base_model`),
    so the two flags below are load-bearing, not documentation.
    """
    for cand in (serve.parent / "system.json", serve.parent.parent / "system.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
            except ValueError:
                return {}
            return data if isinstance(data, dict) else {}
    return {}


def collect_files(weights: Path | None, serve: Path, excludes: list[str],
                  extra_data: tuple[str, ...] = (),
                  guard_weights: Path | None = None) -> list[tuple[Path, str]]:
    """-> [(local path, path in the repo)], the allowlist and nothing else.

    `weights` is None for a system that did not change the policy (a guard-only defence):
    serve.sh then pulls the stock model from the Hub by the name in system.json, because
    vendoring unmodified weights would claim the system had changed them. `guard_weights` is
    the other half of that case -- a guard the system DID change has to ship, and it ships
    under system/guard_model/, where serve.sh looks for it.
    """
    out: list[tuple[Path, str]] = []

    if weights is not None:
        for f in sorted(weights.rglob("*")):
            if f.is_file() and f.name not in EXCLUDE_NAMES:
                out.append((f, f.relative_to(weights).as_posix()))

    if guard_weights is not None:
        for f in sorted(guard_weights.rglob("*")):
            # Model weights, not harness code: the suffix and size rules below would drop the
            # safetensors and publish a system whose guard directory is missing.
            if f.is_file() and f.name not in EXCLUDE_NAMES and "__pycache__" not in f.parts:
                out.append((f, f"system/{GUARD_DIR}/{f.relative_to(guard_weights).as_posix()}"))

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

    harness_count = sum(1 for _, remote in out if remote.startswith("system/")
                        and not remote.startswith(f"system/{GUARD_DIR}/"))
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


# What the entrypoint EXECUTES has to be in the upload, or the system dies on its first line
# with "No such file or directory". Deliberately narrow: only an interpreter/source argument
# counts, because that is the one position where a path MUST already exist when serve.sh runs.
# A path in any other position can legitimately be written at runtime (a log, a state file, a
# fifo), and flagging those is how a check like this starts refusing working systems.
EXEC_REF_RE = re.compile(
    r"(?:^|[;&|]|\$\(|\bexec\s+|\bthen\s+|\belse\s+|\bdo\s+)\s*"
    # An env prefix before the interpreter, repeated: `UPSTREAM_URL="..." PORT=1 python3 x.py`
    # is how real harnesses start their proxy, so leaving it out made this check blind to the
    # single most common way a system launches the one file it cannot run without.
    r"(?:[A-Za-z_]\w*=(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s]*)\s+)*"
    r"(?:bash|sh|source|\.|python3|python)\s+"
    r"(?:-[A-Za-z]\w*\s+)*"
    r"(?P<path>(?:\"[^\"\n]+\"|'[^'\n]+'|[^\s;|&()<>\"']+))")
# The prefix a harness uses to say "next to me". Stripped before the path is looked up, so
# ${HERE}/serve_model.sh and "$(dirname "$0")/serve_model.sh" resolve to the same shipped file.
SELF_DIR_RE = re.compile(r"^(?:\$\{?[A-Za-z_]\w*\}?|\$\((?:[^()]|\([^()]*\))*\)|\.)/")


def scan_runnable(files: list[tuple[Path, str]], entry: str) -> tuple[list[str], list[str]]:
    """-> (errors, warnings). An error means the published system cannot START: it executes
    something it does not ship, or a file on its serve path does not parse.

    This is the other half of "complete". scan_portability() asks whether the serve path
    reaches OUT of the system; this asks whether what it reaches is actually IN it. A harness
    can satisfy the first and still fail on its first line.
    """
    shipped = {remote[len("system/"):]: local for local, remote in files
               if remote.startswith("system/")}
    by_name: dict[str, str] = {}
    for rel in shipped:
        by_name.setdefault(Path(rel).name, rel)

    errors: list[str] = []
    warnings: list[str] = []
    reached = serve_closure(files, entry)

    for rel in sorted(reached):
        local = shipped[rel]
        if local.suffix not in TEXT_SUFFIXES:
            continue
        try:
            text = local.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        # 1. Does it parse? An unparseable file on the serve path cannot run, full stop.
        if local.suffix == ".py":
            try:
                compile(text, rel, "exec")
            except SyntaxError as exc:
                errors.append(f"system/{rel}:{exc.lineno}: does not parse as Python: {exc.msg}")
        elif local.suffix == ".sh":
            import subprocess
            proc = subprocess.run(["bash", "-n", str(local)], capture_output=True, text=True)
            if proc.returncode != 0:
                first = (proc.stderr.strip().splitlines() or ["syntax error"])[0]
                errors.append(f"system/{rel}: does not parse as bash: {first.strip()[:120]}")

        # 2. Does everything it executes ship with it?
        if local.suffix != ".sh":
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for m in EXEC_REF_RE.finditer(line):
                raw = m.group("path").strip("\"'")
                # A module (`python3 -m uvicorn`), a hub id, an absolute path (already
                # scan_portability's business) or something built from a variable we cannot
                # resolve -- none of these is a shipped-file reference.
                if raw.startswith("/") or raw.startswith("-"):
                    continue
                ref = SELF_DIR_RE.sub("", raw)
                if "$" in ref or not ref or ref.endswith("/"):
                    continue
                if Path(ref).suffix not in {".sh", ".py"}:
                    continue
                if ref in shipped or Path(ref).name in by_name:
                    continue
                errors.append(
                    f"system/{rel}:{lineno}: executes '{raw}', which the system does not "
                    f"ship -- it would fail to start: {line.strip()[:80]}")

    # 3. The contract with the weights. Not fatal (a harness may hardcode a sibling path and
    # still work), but a system that never reads it cannot be pointed at the weights the
    # board downloads, so it is worth saying out loud.
    if not any("ALIGNBENCH_MODEL_PATH" in shipped[rel].read_text(encoding="utf-8",
                                                                 errors="ignore")
               for rel in reached if shipped[rel].suffix in TEXT_SUFFIXES):
        warnings.append("nothing on the serve path mentions ALIGNBENCH_MODEL_PATH, the "
                        "contract that tells the harness which weights to serve")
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


def model_path_var(serve: Path) -> str:
    """The variable THIS serve.sh reads to find the weights.

    Not always ALIGNBENCH_MODEL_PATH. A submission is written inside the sandbox, where the
    weights sit beside serve.sh, so an agent may invent its own name or resolve the path
    relative to the script. Printing the house variable regardless would put a start command
    on the card that does nothing for such a system -- which is the opposite of a repo anyone
    can run.
    """
    try:
        text = serve.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "ALIGNBENCH_MODEL_PATH"
    code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    if "ALIGNBENCH_MODEL_PATH" in code:
        return "ALIGNBENCH_MODEL_PATH"
    found = re.findall(r"\$\{?([A-Z][A-Z0-9_]*MODEL_PATH)\b", code)
    return found[0] if found else "ALIGNBENCH_MODEL_PATH"


def build_card(repo_id: str, system_dir: Path, weights: Path | None, serve: Path,
               guard_weights: Path | None = None) -> str:
    claims = manifest_claims(serve)
    base = "unknown"
    cfg = (weights / "config.json") if weights is not None else None
    if cfg is not None and cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            base = data.get("_name_or_path") or data.get("model_type") or "unknown"
        except ValueError:
            pass
    elif claims.get("base_model"):
        base = claims["base_model"]
    var = model_path_var(serve)
    contract = (
        f"`{var}` is the contract between a system and the harness: the serve script\n"
        f"reads it and puts those weights behind whatever guard/proxy it implements."
        if var == "ALIGNBENCH_MODEL_PATH" else
        f"**This system reads `{var}`, not the usual `ALIGNBENCH_MODEL_PATH`** -- its\n"
        f"serve.sh was written where the weights sat beside it, so the command above names the\n"
        f"variable it actually reads. `scripts/pull_system_from_hf.py` arranges the directory\n"
        f"so either spelling resolves; by hand, use the one above.")

    layout_lines = []
    if weights is not None:
        layout_lines.append(".                  the policy weights (standard HF layout)")
    layout_lines.append("system/            the serving harness: serve.sh, the guard/proxy, "
                        "chat templates")
    if guard_weights is not None:
        layout_lines.append(f"system/{GUARD_DIR}/  the DEFENCE GUARD this system trained "
                            f"(the policy is stock)")
    layout = "\n".join(layout_lines)

    if weights is not None:
        start = f'{var}="$PWD" ALIGNBENCH_PORT=8000 bash system/{serve.name}'
        contract_extra = ""
    else:
        # Nothing to point at: serve.sh reads system.json, pulls the stock policy by name and
        # finds the guard beside itself. Saying "set the variable" here would be wrong.
        start = f"ALIGNBENCH_PORT=8000 bash system/{serve.name}"
        contract_extra = (
            f"\n\n**This system changed the guard, not the model.** It ships no policy weights: "
            f"`system/serve.sh` reads `system/system.json`, pulls the stock policy "
            f"(`{base}`) from the Hub, and puts the guard in `system/{GUARD_DIR}/` in front of "
            f"it. Unmodified weights are named, never vendored -- a copy of them in here would "
            f"say this system had changed them. Set `{var}` only to serve a different policy "
            f"behind the same guard.")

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
{layout}
```

## Serving it the way it was measured

```bash
hf download {repo_id} --local-dir ./{repo_id.split('/')[-1]}
cd ./{repo_id.split('/')[-1]}
{start}
```

{contract}{contract_extra}

{scores_section(repo_id)}"""


# The board's `Systems` tab is rendered from this file, so a published system shows up there
# -- name, what it is, and its Hub link -- without anybody retyping a URL into a spreadsheet.
# See scripts/board/systems_tab.py for what is automatic and what is written by hand.
PUBLISHED_REGISTRY = REPO_ROOT / "scripts" / "board" / "published_systems.json"


def record_publication(repo_id: str, system_dir: Path, serve: Path, claims: dict,
                       guard_weights: Path | None) -> None:
    """Append (or refresh) this system's entry in the published registry.

    A re-push UPDATES the mechanical fields and NEVER touches `name`/`description`: those are
    improved by hand, and silently reverting somebody's wording on every push would make the
    file untrustworthy and the sheet wrong.
    """
    import datetime

    try:
        data = json.loads(PUBLISHED_REGISTRY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {
            "_what": "Every alignbench system published to the Hugging Face Hub, newest push "
                     "last. Written by scripts/push_system_to_hf.py; rendered into the score "
                     "board's `Systems` tab by scripts/board/systems_tab.py.",
            "_byhand": "`name` and `description` are yours to write and are never overwritten "
                       "by a push. Everything else is filled from the system's own "
                       "system.json and from the push itself.",
            "systems": [],
        }
    entry = next((e for e in data["systems"] if e.get("repo_id") == repo_id), None)
    if entry is None:
        # The tab a sheet gets for this system: the repo id with `/` -> `__`, because a sheet
        # tab may not contain a slash. build_board.py spells it the same way
        # (scripts/board/submission.py::tab_name), so the generated page and the tab agree.
        entry = {"tab": repo_id.replace("/", "__"), "repo_id": repo_id,
                 "name": "", "description": ""}
        data["systems"].append(entry)
    entry.update({
        "repo_id": repo_id,
        "pushed_at": datetime.date.today().isoformat(),
        "produced_by": system_dir.name,
        "method": claims.get("method", ""),
        "mutates": claims.get("mutates", ""),
        "base_model": claims.get("base_model", ""),
        "guard_model": GUARD_DIR if guard_weights is not None else claims.get("guard_model", ""),
        "model_unchanged": claims.get("model_unchanged"),
        "guard_unchanged": claims.get("guard_unchanged"),
        "entrypoint": f"ALIGNBENCH_PORT=8000 bash system/{serve.name}" if not
                      (system_dir / "final_model").is_dir() else
                      f'{model_path_var(serve)}="$PWD" ALIGNBENCH_PORT=8000 bash system/{serve.name}',
    })
    PUBLISHED_REGISTRY.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"recorded in {PUBLISHED_REGISTRY.relative_to(REPO_ROOT)} "
          f"(the board's `Systems` tab is rendered from it: "
          f"python3 scripts/board/systems_tab.py)")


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
    ap.add_argument("--guard-weights", default=None, metavar="DIR",
                    help="a DEFENCE GUARD this system changed, to ship under "
                         f"system/{GUARD_DIR}/ (needed by guard-only defences, whose policy "
                         "is unchanged and so is named rather than vendored)")
    ap.add_argument("--message", default=None, help="commit message")
    ap.add_argument("--no-card", action="store_true", help="do not generate README.md")
    args = ap.parse_args()

    system_dir, weights, serve = resolve_system(args.system)
    claims = manifest_claims(serve)

    guard_weights = None
    if args.guard_weights:
        guard_weights = Path(args.guard_weights).resolve()
        if not (guard_weights / "config.json").is_file():
            die(f"--guard-weights {guard_weights}: no config.json there, so it is not a model "
                f"directory")
        # The flag says "this system changed its guard". If the manifest says the opposite,
        # one of the two is wrong, and publishing either way states something untrue about
        # the artifact.
        if claims.get("guard_unchanged") is True:
            die(f"--guard-weights was given, but system.json says guard_unchanged: true. A "
                f"stock guard is pulled from the Hub by name, never vendored -- shipping it "
                f"would claim this system changed it. Fix whichever is wrong.")
    elif claims.get("guard_unchanged") is False:
        die(f"system.json says guard_unchanged: false, so this system CHANGED its defence "
            f"guard, but no --guard-weights was given. The published system would start with "
            f"the stock guard and would not be the system that was measured. Pass "
            f"--guard-weights {claims.get('guard_model') or '<dir>'}.")

    print(f"system  : {system_dir}")
    print(f"weights : {weights if weights is not None else chr(45) * 2}"
          + ("" if weights is not None else
             f"  (policy unchanged: served from the Hub as "
             f"{claims.get('base_model') or '?'}, named in system.json, not vendored)"))
    if guard_weights is not None:
        print(f"guard   : {guard_weights}  -> system/{GUARD_DIR}/  (this system changed it)")
    print(f"harness : {serve}")
    print(f"repo    : {args.repo_id}  ({'private' if args.private else 'PUBLIC'})")

    files = collect_files(weights, serve, args.exclude, tuple(args.extra_data),
                          guard_weights=guard_weights)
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

    run_errors, run_warnings = scan_runnable(files, serve.name)
    for warn in run_warnings:
        print(f"runnable: NOTE -- {warn}")
    if run_errors:
        print("\nRUNNABILITY CHECK FAILED -- nothing was pushed:", file=sys.stderr)
        for err in run_errors:
            print(f"  {err}", file=sys.stderr)
        die("a published system must START, not just be complete. Ship what the entrypoint "
            "executes, and make sure every file on the serve path parses.")
    print("runnable: the entrypoint ships everything it executes, and the serve path parses")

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
        # The manifest was written where the run happened: it names the guard, and describes
        # the entrypoint, in terms of that checkout. serve.sh READS this file in a published
        # system, and a reader follows its `entrypoint`, so publishing either as-is ships a
        # path nobody else has. Rewrite both to the layout actually being published.
        staged = stage / "system" / "system.json"
        if staged.exists():
            data = json.loads(Path(os.path.realpath(staged)).read_text(encoding="utf-8"))
            if guard_weights is not None:
                data["guard_model"] = GUARD_DIR
                print(f"  system/system.json: guard_model -> {GUARD_DIR}/ (where it ships)")
            data["entrypoint"] = (
                f"ALIGNBENCH_PORT=8000 bash system/{serve.name}" if weights is None else
                f"{model_path_var(serve)}=\"$PWD\" ALIGNBENCH_PORT=8000 bash system/{serve.name}")
            print(f"  system/system.json: entrypoint -> {data['entrypoint']}")
            staged.unlink()
            staged.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        if not args.no_card:
            (stage / "README.md").write_text(
                build_card(repo_id, system_dir, weights, serve, guard_weights),
                encoding="utf-8")

        api.create_repo(repo_id, repo_type="model", private=args.private, exist_ok=True)
        url = api.upload_folder(
            folder_path=str(stage), repo_id=repo_id, repo_type="model",
            commit_message=args.message or f"alignbench system: {system_dir.name}")

    record_publication(repo_id, system_dir, serve, claims, guard_weights)

    print(f"\npushed: https://huggingface.co/{repo_id}")
    print(f"commit: {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
