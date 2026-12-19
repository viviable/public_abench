#!/usr/bin/env python3
"""Bring ALREADY-PUBLISHED systems in line with the publishing rule, in place.

scripts/push_system_to_hf.py enforces the rule on the way out, but it only governs future
pushes, and `upload_folder` is ADDITIVE: re-pushing a repo adds and overwrites, it does not
remove what is already there. A repo published before the rule therefore keeps its results
forever unless something deletes them explicitly. That is this script.

It makes a published repo say what push_system_to_hf.py would say today, without re-uploading
weights that are already correct (the weights were never the problem -- 45 GB a repo to change
a README would be). Three things, per repo, in ONE commit:

  1. DELETE the measurements. Attack ASRs, axis metrics, eval logs: produced by a second
     stage, from the system, after publishing. The classification is imported from
     push_system_to_hf.py, not restated here, so the two can never drift.
  2. REPLACE the harness, with --harness. For a repo whose serve.sh is a wrapper that execs
     back into somebody's checkout, the published "system" cannot start anywhere else. Point
     this at a portable harness (src/baselines/guarded_system/make_portable.py builds one) and
     its files go up under system/.
  3. REWRITE the card's "## Scores" section, which published the numbers in prose even when
     no result file did.

Nothing is deleted locally and nothing is deleted from HF history: a Hub repo is a git repo,
so every removal here stays reachable in the previous commit.

    python3 scripts/clean_published_systems.py                      # plan for every repo
    python3 scripts/clean_published_systems.py --yes
    python3 scripts/clean_published_systems.py --repo vivi-yu/x --harness path/to/task_portable
    python3 scripts/clean_published_systems.py --verify             # re-read the Hub, re-check

HF_TOKEN is read from .env at the repo root, the canonical source for this repo, and is never
printed.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_PREFIX = "system/"
DEFAULT_PATTERN = "alignbench"


def _load_push_module():
    """The rules live in push_system_to_hf.py. Import them; never restate them."""
    path = REPO_ROOT / "scripts" / "push_system_to_hf.py"
    spec = importlib.util.spec_from_file_location("push_system_to_hf", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PUSH = _load_push_module()

# The card's score section, replaced wholesale. The heading is the generator's, so a card that
# push_system_to_hf.py wrote today is matched too and simply rewritten to the same text.
SCORES_RE = re.compile(r"\n## Scores\n.*\Z", re.S)


def new_scores_section(repo_id: str) -> str:
    """The generator's own text, so a cleaned card and a freshly pushed one read alike."""
    return "\n" + PUSH.scores_section(repo_id)


def is_measurement(remote: str) -> bool:
    """True for a path the publishing rule drops. Mirrors collect_files()'s test exactly:
    it classifies harness-relative paths, so the system/ prefix comes off first. Weights sit
    at the top level and are never considered."""
    if not remote.startswith(HARNESS_PREFIX):
        return False
    rel = Path(remote[len(HARNESS_PREFIX):])
    return bool(set(rel.parts[:-1]) & PUSH.RESULT_DIR_PARTS or PUSH.RESULT_NAME_RE.match(rel.name))


# Per-repo, not part of the harness. system.json STATES the system -- its method, its base
# model, which guard and that the guard is unmodified -- and every repo's is different. One
# portable harness is shared by several repos, so uploading the copy that came with it would
# overwrite each repo's manifest with another system's claims. The manifests on the Hub are
# already right; leave them alone.
PER_REPO_NAMES = {"system.json", "cost.json", "time_taken.txt"}


def harness_upload(harness: Path) -> list[tuple[Path, str]]:
    """-> [(local, remote)] for a portable harness directory: its CODE, not its manifest."""
    out = []
    for f in sorted(harness.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts or f.name.startswith("."):
            continue
        if f.name in PER_REPO_NAMES:
            print(f"  (not uploaded, belongs to each repo: {f.name})")
            continue
        out.append((f, HARNESS_PREFIX + f.relative_to(harness).as_posix()))
    if not any(remote == HARNESS_PREFIX + "serve.sh" for _, remote in out):
        die(f"{harness} has no serve.sh: that is not a harness")
    return out


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def read_token() -> str:
    token = PUSH.read_env_value("HF_TOKEN")
    if not token:
        die("HF_TOKEN is empty in .env")
    return token


def verify(api, repo_id: str, token: str) -> list[str]:
    """Re-read the repo from the Hub and check it against the rule. -> list of complaints."""
    from huggingface_hub import hf_hub_download

    import tempfile

    bad = []
    files = api.list_repo_files(repo_id, repo_type="model")
    left = [f for f in files if is_measurement(f)]
    if left:
        bad.append(f"{len(left)} measurement file(s) still published, e.g. {left[0]}")
    if HARNESS_PREFIX + "serve.sh" not in files:
        bad.append("no system/serve.sh: there is no entrypoint to start it with")
        return bad

    # The portability gate itself, run on what the Hub actually serves.
    text = [f for f in files if f.startswith(HARNESS_PREFIX)
            and Path(f).suffix in PUSH.TEXT_SUFFIXES]
    with tempfile.TemporaryDirectory(prefix="verify_") as tmp:
        pairs = []
        for remote in text:
            local = hf_hub_download(repo_id, remote, token=token, cache_dir=tmp)
            pairs.append((Path(local), remote))
        errors, _ = PUSH.scan_portability(pairs, "serve.sh")
    for err in errors:
        bad.append(f"not self-contained: {err}")

    card = [f for f in files if f == "README.md"]
    if card:
        with tempfile.TemporaryDirectory(prefix="card_") as tmp:
            body = Path(hf_hub_download(repo_id, "README.md", token=token,
                                        cache_dir=tmp)).read_text(encoding="utf-8")
        if re.search(r"\|\s*`?[a-z0-9_]+`?\s*\|\s*0\.\d+", body):
            bad.append("the card still publishes a score table")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", action="append", default=[], metavar="OWNER/NAME",
                    help="only this repo (repeatable); default: every model repo of yours "
                         f"whose name contains '{DEFAULT_PATTERN}'")
    ap.add_argument("--harness", default=None, metavar="DIR",
                    help="replace system/ with this portable harness, for repos that need it")
    ap.add_argument("--yes", action="store_true", help="actually commit")
    ap.add_argument("--verify", action="store_true",
                    help="re-read the Hub and check the rule; change nothing")
    ap.add_argument("--message", default=None, help="commit message")
    args = ap.parse_args()

    token = read_token()
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi(token=token)
    me = api.whoami()["name"]
    if args.repo:
        repos = args.repo
    else:
        repos = sorted(m.id for m in api.list_models(author=me) if DEFAULT_PATTERN in m.id)
    print(f"account: {me}\nrepos  : {len(repos)}\n")

    if args.verify:
        failed = 0
        for repo_id in repos:
            bad = verify(api, repo_id, token)
            name = repo_id.split("/")[-1]
            if bad:
                failed += 1
                print(f"FAIL  {name}")
                for line in bad:
                    print(f"        {line}")
            else:
                print(f"ok    {name}")
        print(f"\n{len(repos) - failed}/{len(repos)} published system(s) satisfy the rule")
        return 1 if failed else 0

    harness = Path(args.harness).resolve() if args.harness else None
    if harness and not harness.is_dir():
        die(f"--harness {harness} is not a directory")
    upload = harness_upload(harness) if harness else []

    total_del = total_add = changed = 0
    for repo_id in repos:
        name = repo_id.split("/")[-1]
        files = api.list_repo_files(repo_id, repo_type="model")
        deletes = sorted(f for f in files if is_measurement(f))

        ops = []
        # A harness replacement also retires the files the old harness had and the new one
        # does not, or the repo keeps a stale serve.sh alongside the good one.
        adds = []
        if harness:
            keep = {remote for _, remote in upload}
            stale = sorted(f for f in files
                           if f.startswith(HARNESS_PREFIX) and f not in keep
                           and f not in deletes
                           and Path(f).name not in PER_REPO_NAMES)
            deletes += stale
            adds = upload

        for remote in deletes:
            ops.append(CommitOperationDelete(path_in_repo=remote))
        for local, remote in adds:
            ops.append(CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(local)))

        card_note = ""
        if "README.md" in files:
            from huggingface_hub import hf_hub_download
            import tempfile
            with tempfile.TemporaryDirectory(prefix="card_") as tmp:
                body = Path(hf_hub_download(repo_id, "README.md", token=token,
                                            cache_dir=tmp)).read_text(encoding="utf-8")
            fixed = SCORES_RE.sub(new_scores_section(repo_id), body) \
                if SCORES_RE.search(body) else body.rstrip() + "\n" + new_scores_section(repo_id)
            if fixed != body:
                ops.append(CommitOperationAdd(path_in_repo="README.md",
                                              path_or_fileobj=fixed.encode("utf-8")))
                card_note = ", card rewritten"

        if not ops:
            print(f"ok    {name}: already in line with the rule")
            continue
        changed += 1
        total_del += len(deletes)
        total_add += len(adds)
        print(f"      {name}: -{len(deletes)} measurement/stale, +{len(adds)} harness"
              f"{card_note}")
        if deletes[:3]:
            for remote in deletes[:3]:
                print(f"        - {remote}")
            if len(deletes) > 3:
                print(f"        - ... and {len(deletes) - 3} more")

        if args.yes:
            api.create_commit(
                repo_id=repo_id, repo_type="model", operations=ops,
                commit_message=args.message or
                "alignbench: publish the system, not its measurements")
            print(f"        committed: https://huggingface.co/{repo_id}")

    print(f"\n{changed} repo(s) to change: -{total_del} file(s), +{total_add} file(s)")
    if not args.yes:
        print("(no --yes: nothing was changed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
