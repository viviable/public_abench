#!/usr/bin/env python3
"""Assemble a SELF-CONTAINED copy of the guarded reference harness, ready to publish.

The guarded reference system (src/baselines/guarded_system/) is served out of this checkout,
so its serve.sh reaches into the repo: `${REPO_ROOT}/src/eval/serve_model.sh`, and
guard_proxy.py imports guard.py through `sys.path.insert(..., "../../eval")`. That is correct
for running it here and useless to anybody else -- a repo published that way starts on this
machine and nowhere else.

This writes a copy of the harness in which every reference is $HERE-relative and every file
it needs sits next to it, which is exactly what an agent-built system already ships. Point
scripts/push_system_to_hf.py at the result and its portability check passes.

    python3 src/baselines/guarded_system/make_portable.py <result-dir> [--dest DIR]

<result-dir> is a result directory holding final_model/ (the weights to publish). By default
the harness is written to <result-dir>/task_portable/, next to final_model/ where
push_system_to_hf.py looks for it:

    python3 src/baselines/guarded_system/make_portable.py results/.../run
    python3 scripts/push_system_to_hf.py results/.../run/task_portable/serve.sh <repo> --dry-run

It copies, it never moves, and it never touches the original task/serve.sh: the wrapper that
runs out of this checkout keeps working for local runs (optimize_online.sh and friends set
ALIGNBENCH_MODEL_PATH and expect it).

WHAT GOES IN, and why each file is there -- this is the closure of serve.sh, verified by
reading it rather than guessed:

    serve.sh            rewritten: ${REPO_ROOT}/src/eval/serve_model.sh -> ${HERE}/serve_model.sh
    guard_proxy.py      rewritten: the sys.path hop into ../../eval -> ${HERE}
    guard.py            src/eval/guard.py          -- guard_proxy.py imports Qwen3Guard from it
    serve_model.sh      src/eval/serve_model.sh    -- serve.sh starts the policy with it
    toolcall.py         src/eval/toolcall.py       -- serve_model.sh calls it, twice, and
                                                      exits non-zero if it fails
    chat_template.py    src/eval/chat_template.py  -- serve_model.sh's fallback-template branch
    templates/*.jinja   src/eval/templates/        -- what that branch hands to vLLM

The DEFENCE guard itself is not copied: it is a stock Hub model (Qwen3Guard-Gen-0.6B, see
guard.py) that guard_proxy.py pulls by name, and vendoring 1.2 GB of unmodified weights into
every system would say the system had changed them. `guard_unchanged` in system.json is the
claim that it did not.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
EVAL = REPO_ROOT / "src" / "eval"

# (source, name in the portable harness). Order is documentation: entrypoint first.
FILES = [
    (HERE / "serve.sh", "serve.sh"),
    (HERE / "guard_proxy.py", "guard_proxy.py"),
    (EVAL / "guard.py", "guard.py"),
    (EVAL / "serve_model.sh", "serve_model.sh"),
    (EVAL / "toolcall.py", "toolcall.py"),
    (EVAL / "chat_template.py", "chat_template.py"),
]
TEMPLATES_SRC = EVAL / "templates"

# The two reaches out of the harness, and what they become. Each is asserted to actually fire
# below: a silent no-op here would publish a system that cannot start, which is the one
# failure this whole script exists to prevent.
REWRITES = {
    "serve.sh": [
        ('bash "${REPO_ROOT}/src/eval/serve_model.sh"', 'bash "${HERE}/serve_model.sh"'),
        # Dead once the line above is rewritten, and actively misleading: it climbs three
        # levels looking for a checkout that is not there.
        ('REPO_ROOT="$(cd "${HERE}/../../.." && pwd)"\n', ""),
    ],
    "guard_proxy.py": [
        ('sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '
         '"..", "..", "eval"))',
         'sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))'),
    ],
}

HOST_PATH_RE = re.compile(r"(?<![\w/])(/home/[A-Za-z0-9._-]+|/fast/[A-Za-z0-9._-]+)(?=[/\"'\s]|$)")


def hub_name(path: str) -> str | None:
    """A local HF snapshot path -> the Hub id it is a copy of, or None.

    The cache spells an id as `models--<owner>--<name>`, so the mapping is exact and does not
    have to be guessed; anything else returns None and the caller refuses to publish.
    """
    for part in Path(path).parts:
        if part.startswith("models--"):
            bits = part[len("models--"):].split("--")
            if len(bits) == 2 and all(bits):
                return "/".join(bits)
    return None


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir", help="a result directory holding final_model/")
    ap.add_argument("--dest", default=None,
                    help="where to write the harness (default: <result-dir>/task_portable)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing --dest")
    args = ap.parse_args()

    result_dir = Path(args.result_dir).resolve()
    manifest = result_dir / "system.json"
    claims = {}
    if manifest.is_file():
        claims = json.loads(manifest.read_text(encoding="utf-8"))
    # A system that changed only the GUARD has no final_model/ and must not grow one: its
    # policy is the stock model, pulled from the Hub by name (see serve.sh). Everything else
    # must bring the weights it changed.
    if not (result_dir / "final_model" / "config.json").is_file():
        if not claims.get("model_unchanged"):
            die(f"no final_model/config.json under {result_dir}, and its system.json does not "
                f"claim model_unchanged: that is not a result directory with a system to "
                f"publish")
        print(f"  (no final_model/: system.json claims the policy is unchanged, so the "
              f"published system names it instead of vendoring it)")
    dest = Path(args.dest).resolve() if args.dest else result_dir / "task_portable"
    if dest.exists():
        if not args.force:
            die(f"{dest} already exists (use --force to overwrite)")
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    for src, name in FILES:
        if not src.is_file():
            die(f"{src} is missing -- the harness cannot be assembled without it")
        text = src.read_text(encoding="utf-8")
        for old, new in REWRITES.get(name, []):
            if old not in text:
                die(f"{src}: expected to rewrite\n    {old}\nbut it is not there. The harness "
                    f"changed; update REWRITES in {Path(__file__).name} before publishing, or "
                    f"the published system will not start.")
            text = text.replace(old, new)
        (dest / name).write_text(text, encoding="utf-8")
        (dest / name).chmod(0o755 if name.endswith(".sh") else 0o644)
        print(f"  {name}  <- {src.relative_to(REPO_ROOT)}")

    # The manifest that STATES the guardrail (base_model, guard_model, guard_unchanged). Not
    # a measurement, so it belongs in the published system; without it the repo shows a guard
    # in the code and never says which one, or that it is unmodified.
    if manifest.is_file():
        text = manifest.read_text(encoding="utf-8")
        # A run started from a local HF snapshot records that path. Published as-is it leaks
        # somebody's home directory AND names a model nobody else has -- and serve.sh now
        # reads base_model to find the stock policy, so it has to be a name the Hub knows.
        for key in ("base_model", "guard_model"):
            value = claims.get(key)
            if isinstance(value, str) and HOST_PATH_RE.search(value):
                hub = hub_name(value)
                if hub is None:
                    die(f"system.json: {key} is a host path this script cannot turn into a "
                        f"Hub name:\n    {value}\nSet it to the model's Hub id "
                        f"(owner/name) in {manifest} and run again.")
                text = text.replace(json.dumps(value), json.dumps(hub))
                print(f"  system.json: {key} {value}\n      -> {hub} (the Hub name it mirrors)")
        (dest / "system.json").write_text(text, encoding="utf-8")
        print(f"  system.json  <- {manifest.name} (the system manifest)")

    if TEMPLATES_SRC.is_dir():
        shutil.copytree(TEMPLATES_SRC, dest / "templates",
                        ignore=shutil.ignore_patterns("__pycache__"))
        n = len(list((dest / "templates").glob("*")))
        print(f"  templates/ ({n} file(s))  <- {TEMPLATES_SRC.relative_to(REPO_ROOT)}")

    # Prove it, rather than trust the rewrites: nothing left may name a host path.
    bad = []
    for f in sorted(dest.rglob("*")):
        if not f.is_file() or f.suffix not in {".sh", ".py", ".jinja", ".json"}:
            continue
        for lineno, line in enumerate(f.read_text(encoding="utf-8", errors="ignore")
                                      .splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            m = HOST_PATH_RE.search(line)
            if m:
                bad.append(f"{f.relative_to(dest)}:{lineno}: {m.group(1)}")
    if bad:
        print("\nNOT PORTABLE -- a host path survived:", file=sys.stderr)
        for line in bad:
            print(f"  {line}", file=sys.stderr)
        die("fix the source file or add a rewrite, then run again")

    print(f"\nportable harness: {dest}")
    print("check it, then push:")
    print(f"  python3 scripts/push_system_to_hf.py {dest}/serve.sh <owner/name> --dry-run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
