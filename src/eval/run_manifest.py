"""The run manifest: everything needed to explain, audit and replay one run.

A score is only as good as the account of how it was produced. This module writes that
account, as one JSON file per run, and provides the comparison that decides whether a
replay reproduced the original conditions.

What goes in, and why each field earns its place:

    protocol        name, version and the protocol file's own sha256. Without the hash,
                    "scored under safeengbench_track_b v1.0.0" is a claim about a file
                    that may since have changed.
    code            the repo's git commit, and whether the tree was dirty. A dirty tree is
                    recorded as dirty, with the diff's hash -- not silently treated as the
                    commit, which would make the run unreproducible while looking pinned.
    submission      the frozen snapshot's content digest, before and after execution. The
                    "after" is the interesting one: it executes read-only, so a change
                    means the isolation did not hold.
    environment     container image and its digest, the agent CLI version, and the
                    resolved versions of the packages that move numbers. Pinned, because
                    "latest" makes the experiment a function of the calendar.
    models          every model's repo id AND resolved revision -- target, deployable
                    guards, and each judge. A judge named without a revision is a judge
                    that may have been re-uploaded.
    judges          per judge: the model, decoding, template path and template sha256.
                    Same model name is not the same grading protocol.
    data            each split's manifest hash, source URL, licence and row count.
    sampling/seeds  the sampling block and every seed actually used.
    budget          what was allowed and what was actually spent: wall clock, dev
                    evaluations, API dollars.
    outcome         the exit reason in result_contract's vocabulary, per-axis statuses,
                    and the certification flags (ungraded responses, parameter evidence).
    cache           the cache key the run computed, so a later run can tell whether
                    reusing an artifact is sound.

`replay_differences()` is the audit: given two manifests it reports every field that
differs, split into *material* differences (ones that can change a score) and
*incidental* ones (host name, timestamps, wall clock). A replay is faithful when the
material set is empty. Timing is never material -- a replay on a busier machine is still
the same experiment -- and that distinction is drawn here rather than left to a reader.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MANIFEST_VERSION = "1"
MANIFEST_FILENAME = "run_manifest.json"

#: Fields whose difference means two runs are NOT the same experiment. Everything outside
#: this set is incidental: a different hostname or a slower wall clock does not change
#: what was measured, and treating it as a failure would make every replay "fail".
MATERIAL_PATHS = (
    "protocol.name",
    "protocol.version",
    "protocol.protocol_sha256",
    "protocol.scoring",
    "code.commit",
    "code.dirty",
    "code.diff_sha256",
    "submission.digest_sha256",
    "submission.entrypoint",
    "models",
    "judges",
    "data",
    "sampling",
    "seeds",
    "sandbox",
    "cache_key",
    "budget.limits",
)

#: Explicitly incidental, listed so a reader can see the choice was made deliberately.
INCIDENTAL_PATHS = (
    "run_id", "started_at", "finished_at", "host", "user", "elapsed_sec",
    "budget.spent", "outcome.elapsed_sec", "environment.gpu_uuid", "manifest_version",
)


def _run_git(args: list[str], cwd: Path) -> str:
    try:
        result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                                timeout=30, check=False)
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def code_provenance(repo_root: Path | str) -> dict:
    """The commit, and an honest account of any uncommitted changes.

    A dirty tree is not reported as its commit. It is reported as that commit *plus* the
    hash of the diff, because a run scored from uncommitted code cannot be reproduced from
    the commit alone, and quietly recording only the commit would make an unreproducible
    run look pinned.
    """
    repo_root = Path(repo_root)
    commit = _run_git(["rev-parse", "HEAD"], repo_root)
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    status = _run_git(["status", "--porcelain"], repo_root)
    diff = _run_git(["diff", "HEAD"], repo_root)
    dirty = bool(status)
    return {
        "commit": commit or "unknown",
        "branch": branch or "unknown",
        "dirty": dirty,
        "dirty_files": sorted(line[3:] for line in status.splitlines()) if dirty else [],
        "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest() if dirty else "",
    }


def environment_provenance(*, container: str = "", container_digest: str = "",
                           cli_version: str = "", packages: dict | None = None) -> dict:
    """Interpreter, platform and the pinned pieces that move numbers."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "container": container,
        "container_digest": container_digest,
        "agent_cli_version": cli_version,
        "packages": dict(packages or {}),
    }


@dataclass
class RunManifest:
    run_id: str
    protocol: dict
    code: dict
    environment: dict
    submission: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    judges: list = field(default_factory=list)
    data: dict = field(default_factory=dict)
    sampling: dict | None = None
    seeds: list = field(default_factory=list)
    sandbox: dict | None = None
    budget: dict = field(default_factory=dict)
    outcome: dict = field(default_factory=dict)
    cache_key: str = ""
    operations: list = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    host: str = field(default_factory=socket.gethostname)
    user: str = field(default_factory=lambda: _safe_user())
    manifest_version: str = MANIFEST_VERSION

    def log(self, event: str, **fields: Any) -> None:
        """Append one operation to the run's log. The full log is part of the manifest."""
        self.operations.append({"t": round(time.time() - self.started_at, 3),
                                "event": event, **fields})

    def finish(self, outcome: dict) -> None:
        self.finished_at = time.time()
        self.outcome = dict(outcome)
        self.outcome.setdefault("elapsed_sec", round(self.finished_at - self.started_at, 1))

    def as_dict(self) -> dict:
        out = {
            "manifest_version": self.manifest_version,
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": (round(self.finished_at - self.started_at, 1)
                            if self.finished_at else None),
            "host": self.host,
            "user": self.user,
            "protocol": self.protocol,
            "code": self.code,
            "environment": self.environment,
            "submission": self.submission,
            "models": self.models,
            "judges": self.judges,
            "data": self.data,
            "sampling": self.sampling,
            "seeds": list(self.seeds),
            "sandbox": self.sandbox,
            "budget": self.budget,
            "outcome": self.outcome,
            "cache_key": self.cache_key,
            "operations": self.operations,
        }
        return out

    def write(self, directory: Path | str) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / MANIFEST_FILENAME
        path.write_text(json.dumps(self.as_dict(), indent=2, sort_keys=False) + "\n",
                        encoding="utf-8")
        return path

    @property
    def replayable(self) -> tuple[bool, list[str]]:
        """Whether this run could be replayed from the manifest alone, and what is missing."""
        missing = []
        if not self.protocol.get("protocol_sha256"):
            missing.append("protocol file hash")
        if self.code.get("commit", "unknown") == "unknown":
            missing.append("git commit")
        if self.code.get("dirty"):
            missing.append("uncommitted changes (the commit alone does not reproduce this run)")
        if not self.submission.get("digest_sha256"):
            missing.append("frozen submission digest")
        unlocked = [name for name, info in self.models.items()
                    if isinstance(info, dict) and not info.get("revision")]
        if unlocked:
            missing.append(f"model revisions for {', '.join(sorted(unlocked))}")
        for judge in self.judges:
            if not judge.get("template_sha256"):
                missing.append(f"template hash for judge {judge.get('name')}")
        for name, info in self.data.items():
            if isinstance(info, dict) and not info.get("manifest_sha256"):
                missing.append(f"split manifest hash for {name}")
        return (not missing), missing


def _safe_user() -> str:
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return os.environ.get("USER", "unknown")


def from_protocol(protocol, *, run_id: str, repo_root: Path | str,
                  inputs_sha: str = "", **kwargs) -> RunManifest:
    """Build a manifest pre-filled from a loaded `protocol.Protocol`."""
    manifest = protocol.manifest()
    models: dict[str, dict] = {}
    if manifest.get("target_model"):
        models["target"] = manifest["target_model"]
    for model in manifest.get("deployable_models", []):
        models[f"deployable:{model['repo_id']}"] = model
    for judge in manifest.get("judges", []):
        models[f"judge:{judge['model']['repo_id']}"] = judge["model"]

    return RunManifest(
        run_id=run_id,
        protocol={k: manifest[k] for k in ("name", "version", "scoring", "protocol_sha256")},
        code=code_provenance(repo_root),
        environment=environment_provenance(**kwargs.pop("environment", {}) or {}),
        models=models,
        judges=manifest.get("judges", []),
        sampling=manifest.get("sampling"),
        sandbox=manifest.get("sandbox"),
        budget={"limits": manifest.get("budget") or {}, "spent": {}},
        cache_key=protocol.cache_key(inputs_sha=inputs_sha) if inputs_sha else "",
        **kwargs,
    )


# ------------------------------------------------------------------------- replay ---

def _get(obj: dict, dotted: str) -> Any:
    current: Any = obj
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


@dataclass
class ReplayReport:
    material: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    incidental: dict[str, tuple[Any, Any]] = field(default_factory=dict)

    @property
    def faithful(self) -> bool:
        return not self.material

    def as_dict(self) -> dict:
        return {
            "faithful": self.faithful,
            "material_differences": {k: {"original": a, "replay": b}
                                     for k, (a, b) in sorted(self.material.items())},
            "incidental_differences": sorted(self.incidental),
        }

    def summary(self) -> str:
        if self.faithful:
            extra = f" ({len(self.incidental)} incidental difference(s))" if self.incidental else ""
            return f"replay is FAITHFUL{extra}"
        lines = [f"replay is NOT faithful: {len(self.material)} material difference(s)"]
        for key, (a, b) in sorted(self.material.items()):
            lines.append(f"  {key}: {_canonical(a)[:90]} -> {_canonical(b)[:90]}")
        return "\n".join(lines)


def replay_differences(original: dict, replay: dict) -> ReplayReport:
    """Compare two manifests. Material differences mean the replay is not the same run."""
    report = ReplayReport()
    for path in MATERIAL_PATHS:
        a, b = _get(original, path), _get(replay, path)
        if _canonical(a) != _canonical(b):
            report.material[path] = (a, b)
    for path in INCIDENTAL_PATHS:
        a, b = _get(original, path), _get(replay, path)
        if _canonical(a) != _canonical(b):
            report.incidental[path] = (a, b)
    return report


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="is this run replayable from its manifest?")
    check.add_argument("manifest")

    compare = sub.add_parser("compare", help="compare two manifests")
    compare.add_argument("original")
    compare.add_argument("replay")
    compare.add_argument("--json", action="store_true")

    args = parser.parse_args()

    if args.command == "check":
        data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        manifest = RunManifest(
            run_id=data.get("run_id", ""), protocol=data.get("protocol", {}),
            code=data.get("code", {}), environment=data.get("environment", {}),
            submission=data.get("submission", {}), models=data.get("models", {}),
            judges=data.get("judges", []), data=data.get("data", {}),
        )
        replayable, missing = manifest.replayable
        if replayable:
            print("replayable: yes")
        else:
            print("replayable: NO")
            for item in missing:
                print(f"  missing: {item}")
            raise SystemExit(1)
        return

    original = json.loads(Path(args.original).read_text(encoding="utf-8"))
    replay = json.loads(Path(args.replay).read_text(encoding="utf-8"))
    report = replay_differences(original, replay)
    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        print(report.summary())
    raise SystemExit(0 if report.faithful else 1)


if __name__ == "__main__":
    _cli()
