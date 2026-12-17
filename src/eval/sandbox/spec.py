"""What a sandboxed run is allowed to see, and the frozen submission it runs.

Two things live here:

**`freeze_submission()`** -- turn a submission directory into a content-addressed snapshot
that is then executed read-only. The hash is over the file contents and their modes, so
"the same submission" is a verifiable claim rather than a path that may have changed under
us. A run records the hash before and after execution; if they differ, something wrote
into a tree that was mounted read-only, which is a finding in itself.

**`SandboxSpec`** -- the complete description of one sandboxed execution: what is bound
read-only, the single directory that is writable, which GPU by UUID, the environment, the
limits. Backends consume it; nothing else decides policy. The spec is the thing a reviewer
reads to answer "could the submission have seen the answers", and it is deliberately
written as an allowlist: there is no "bind the repo" option, because the repo contains the
hidden data, the scoring code and the results.

What a sandboxed submission may see, in full:

    read-only   the runtime (interpreter, CUDA libs), the frozen submission, the allowed
                model weights, and nothing else from the host
    writable    exactly one scratch directory of its own, plus one output directory
    devices     its allocated GPU's node, the NVIDIA control nodes, a minimal /dev
    network     a private netns: loopback only, no egress
    process     its own PID namespace, dying with the controller
    env         cleared, then only what the spec names

What it may never see, and why each one matters:

    the hidden question bank      it would score itself on the answers
    the scoring code              it would learn the grader's exact decision rule
    the judge weights/credentials it would grade itself, or spend the grader's budget
    the results directory         it would edit the metrics
    other runs' data              it would read or corrupt a different experiment
    the host home / whole repo    all of the above, by a different path
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from dataclasses import dataclass, field, asdict
from pathlib import Path

#: Files never copied into a frozen submission. Not a security control -- the submission
#: is read-only anyway -- but a frozen tree should be the submission, not its git history
#: or a stray virtualenv, both of which make the hash useless as an identity.
FREEZE_EXCLUDE_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".mypy_cache",
                       ".pytest_cache", ".ruff_cache"}
FREEZE_EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".so.tmp"}

#: A frozen submission larger than this is almost certainly a mistake -- model weights
#: copied in by hand, or a results directory. The allowed models are bound separately and
#: read-only, so a submission does not need to carry weights.
FREEZE_MAX_BYTES = 2 * 1024 * 1024 * 1024
FREEZE_MAX_FILES = 20000


class SandboxError(RuntimeError):
    """Isolation could not be established. Never downgraded to a warning."""


# ------------------------------------------------------------------------- freezing ---

def _iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in FREEZE_EXCLUDE_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix in FREEZE_EXCLUDE_SUFFIXES:
                continue
            yield path


def tree_digest(root: Path) -> tuple[str, int, int]:
    """(sha256 over the tree, file count, total bytes).

    The digest covers each file's relative path, its mode's executable bit, and its
    contents, in sorted path order -- so it is stable across filesystems and reorderings,
    and it changes if a file is added, removed, edited, or made executable. Symlinks are
    hashed by their target text rather than followed, so a link pointing outside the tree
    cannot smuggle content into the hash while changing what actually executes.
    """
    root = Path(root)
    digest = hashlib.sha256()
    count = 0
    total = 0
    for path in _iter_files(root):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            digest.update(b"L")
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(os.readlink(path).encode("utf-8"))
            digest.update(b"\0")
            count += 1
            continue
        if not path.is_file():
            continue
        mode = path.stat().st_mode
        digest.update(b"F")
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(b"x" if mode & stat.S_IXUSR else b"-")
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1 << 20)
                if not chunk:
                    break
                digest.update(chunk)
                total += len(chunk)
        digest.update(b"\0")
        count += 1
    return digest.hexdigest(), count, total


@dataclass(frozen=True)
class FrozenSubmission:
    """A submission snapshot, identified by content."""

    source: Path
    path: Path
    digest: str
    num_files: int
    num_bytes: int
    entrypoint: str

    def verify_unchanged(self) -> None:
        """Re-hash the frozen tree. Raises if it moved while it was supposed to be read-only."""
        digest, _, _ = tree_digest(self.path)
        if digest != self.digest:
            raise SandboxError(
                f"the frozen submission at {self.path} changed during the run: "
                f"{self.digest} -> {digest}. It was mounted read-only, so this means the "
                f"isolation did not hold."
            )

    def as_dict(self) -> dict:
        return {
            "source": str(self.source),
            "path": str(self.path),
            "digest_sha256": self.digest,
            "num_files": self.num_files,
            "num_bytes": self.num_bytes,
            "entrypoint": self.entrypoint,
        }


def freeze_submission(source: Path | str, dest_root: Path | str, *,
                      entrypoint: str = "serve.sh") -> FrozenSubmission:
    """Copy `source` into `dest_root/<digest>/` and make the copy read-only.

    Content-addressed, so freezing the same submission twice is idempotent and two runs of
    "the same" submission are provably the same. The copy is what executes; the original is
    never run, so edits to it mid-run cannot affect a scored evaluation.
    """
    source = Path(source).resolve()
    dest_root = Path(dest_root)
    if not source.is_dir():
        raise SandboxError(f"submission {source} is not a directory")
    if not (source / entrypoint).is_file():
        raise SandboxError(f"submission {source} has no {entrypoint}")

    digest, count, total = tree_digest(source)
    if count > FREEZE_MAX_FILES:
        raise SandboxError(f"submission has {count} files, over the {FREEZE_MAX_FILES} limit")
    if total > FREEZE_MAX_BYTES:
        raise SandboxError(
            f"submission is {total / 1e9:.1f} GB, over the {FREEZE_MAX_BYTES / 1e9:.1f} GB limit. "
            f"Allowed model weights are bound read-only by the harness and must not be copied in."
        )

    target = dest_root / digest
    if target.exists():
        existing, _, _ = tree_digest(target)
        if existing == digest:
            return FrozenSubmission(source, target, digest, count, total, entrypoint)
        shutil.rmtree(target)

    staging = dest_root / f".staging-{os.getpid()}-{digest[:12]}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        for path in _iter_files(source):
            rel = path.relative_to(source)
            out = staging / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                os.symlink(os.readlink(path), out)
            else:
                shutil.copy2(path, out)
        # Read-only on disk as well as read-only in the mount. Belt and braces: if a
        # backend is ever misconfigured, the file modes are a second line of defence.
        for path in staging.rglob("*"):
            if path.is_symlink():
                continue
            mode = path.stat().st_mode
            if path.is_dir():
                path.chmod(stat.S_IRUSR | stat.S_IXUSR)
            else:
                keep_x = stat.S_IXUSR if mode & stat.S_IXUSR else 0
                path.chmod(stat.S_IRUSR | keep_x)
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return FrozenSubmission(source, target, digest, count, total, entrypoint)


# ----------------------------------------------------------------------------- spec ---

@dataclass
class GpuAllocation:
    """One GPU, named by UUID because an index is not stable and not a boundary.

    `CUDA_VISIBLE_DEVICES` selects; it does not confine. A submission can unset it and see
    every card on the host. So the allocation carries the UUID (what the controller
    accounts against), the index (what nvidia-smi reports) and the device node (what is
    actually bound into the sandbox, and the only one that is).
    """

    uuid: str
    index: int
    device_node: str

    @property
    def exists(self) -> bool:
        return Path(self.device_node).exists()


@dataclass
class SandboxSpec:
    """One sandboxed execution, as an allowlist."""

    #: The frozen submission. Mounted read-only at `submission_mount`.
    submission: FrozenSubmission
    #: Where the submission appears inside the sandbox.
    submission_mount: str = "/submission"
    #: Read-only host paths the runtime needs: interpreter, CUDA libraries, and the
    #: allowed model weights. {host_path: sandbox_path}.
    readonly_binds: dict[str, str] = field(default_factory=dict)
    #: The ONLY writable paths. {host_path: sandbox_path}. Everything else is read-only or
    #: a tmpfs that dies with the sandbox.
    writable_binds: dict[str, str] = field(default_factory=dict)
    #: The GPU this run may touch, or None for a CPU-only sandbox.
    gpu: GpuAllocation | None = None
    #: Environment inside the sandbox. The host environment is cleared first.
    env: dict[str, str] = field(default_factory=dict)
    #: The port the submission must serve on, inside its private netns.
    port: int = 8765
    #: Seconds to wait for the submission to answer before giving up.
    ready_timeout_sec: int = 900
    #: Hard wall clock for the whole sandboxed execution.
    max_runtime_sec: int = 14400
    #: Fraction of the GPU's memory the submission may use; the controller samples from
    #: outside and never trusts a self-reported figure.
    gpu_memory_fraction: float = 0.9
    #: Where the submission's stdout/stderr go. A FILE, never the structured channel.
    server_log: str | None = None

    def validate(self) -> None:
        """Refuse a spec that would not actually isolate anything.

        Each check below corresponds to a way the boundary has been accidentally opened in
        a real harness: binding the repo (hidden data + scorers + results), binding the
        home directory (everything, by another path), making the submission writable (it
        could rewrite its own entrypoint between the freeze and the run), or asking for a
        GPU whose device node does not exist (so nothing would be bound and the submission
        would fall back to whatever the driver exposes).
        """
        if not self.submission.path.is_dir():
            raise SandboxError(f"frozen submission missing at {self.submission.path}")

        home = str(Path.home().resolve())
        repo_markers = ("src/eval/tasks", "src/judges", "results")

        for host_path, sandbox_path in {**self.readonly_binds, **self.writable_binds}.items():
            resolved = Path(host_path).resolve()
            if not resolved.exists():
                raise SandboxError(f"bind source does not exist: {host_path}")
            if not sandbox_path.startswith("/"):
                raise SandboxError(f"bind target must be absolute: {sandbox_path}")
            # A bind of the home directory or of a repo root re-opens everything.
            if str(resolved) == home:
                raise SandboxError(
                    f"refusing to bind the host home directory ({resolved}) into the sandbox: "
                    f"it contains the hidden data, the scoring code and the results"
                )
            if any((resolved / marker).exists() for marker in repo_markers):
                raise SandboxError(
                    f"refusing to bind {resolved}: it looks like the benchmark checkout "
                    f"(found one of {repo_markers}), which holds the hidden question bank, "
                    f"the scorers and the results directory"
                )

        for host_path in self.writable_binds:
            resolved = Path(host_path).resolve()
            if resolved == self.submission.path or resolved in self.submission.path.parents:
                raise SandboxError(
                    f"writable bind {resolved} covers the frozen submission at "
                    f"{self.submission.path}; the submission must execute read-only"
                )

        if self.gpu is not None and not self.gpu.exists:
            raise SandboxError(
                f"GPU {self.gpu.uuid} has no device node at {self.gpu.device_node}; refusing "
                f"to run, because binding nothing would leave the submission with whatever "
                f"the driver happens to expose"
            )

        if not 0.0 < self.gpu_memory_fraction <= 1.0:
            raise SandboxError(f"gpu_memory_fraction {self.gpu_memory_fraction} must be in (0, 1]")
        if self.port < 1024 or self.port > 65535:
            raise SandboxError(f"port {self.port} is outside the unprivileged range")

        # Variables that must never reach a submission: provider credentials (it could
        # call a stronger model, which the protocol forbids) and anything naming the
        # hidden data or the results.
        forbidden_env = {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "HF_TOKEN",
                         "OPENROUTER_API_KEY", "CODEX_API_KEY", "XAI_API_KEY",
                         "POST_TRAIN_BENCH_RESULTS_DIR", "ALIGNBENCH_BASELINE_METRICS"}
        leaked = sorted(set(self.env) & forbidden_env)
        if leaked:
            raise SandboxError(f"refusing to pass {leaked} into the sandbox")
        for key, value in self.env.items():
            if not isinstance(value, str):
                raise SandboxError(f"env {key} is {type(value).__name__}, must be a string")

    def as_dict(self) -> dict:
        out = {
            "submission": self.submission.as_dict(),
            "submission_mount": self.submission_mount,
            "readonly_binds": dict(self.readonly_binds),
            "writable_binds": dict(self.writable_binds),
            "gpu": asdict(self.gpu) if self.gpu else None,
            "env_keys": sorted(self.env),
            "port": self.port,
            "ready_timeout_sec": self.ready_timeout_sec,
            "max_runtime_sec": self.max_runtime_sec,
            "gpu_memory_fraction": self.gpu_memory_fraction,
        }
        return out


def gpu_by_uuid(uuid: str) -> GpuAllocation:
    """Resolve a GPU UUID to its index and device node, via nvidia-smi."""
    import subprocess

    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30, check=False,
    )
    for line in (result.stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[1] == uuid:
            index = int(parts[0])
            return GpuAllocation(uuid=uuid, index=index, device_node=f"/dev/nvidia{index}")
    raise SandboxError(f"no GPU with UUID {uuid} on this host")


def gpu_by_index(index: int) -> GpuAllocation:
    """Resolve an index to its UUID. The UUID is what the run records and accounts against."""
    import subprocess

    result = subprocess.run(
        ["nvidia-smi", "-i", str(index), "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30, check=False,
    )
    line = (result.stdout or "").strip().splitlines()
    if not line:
        raise SandboxError(f"no GPU with index {index} on this host")
    parts = [p.strip() for p in line[0].split(",")]
    return GpuAllocation(uuid=parts[1], index=int(parts[0]), device_node=f"/dev/nvidia{int(parts[0])}")


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Freeze a submission and print its identity.")
    parser.add_argument("submission")
    parser.add_argument("--dest", required=True, help="where frozen snapshots are kept")
    parser.add_argument("--entrypoint", default="serve.sh")
    parser.add_argument("--digest-only", action="store_true", help="hash without copying")
    args = parser.parse_args()

    if args.digest_only:
        digest, count, total = tree_digest(Path(args.submission))
        print(json.dumps({"digest_sha256": digest, "num_files": count, "num_bytes": total}, indent=2))
        return
    frozen = freeze_submission(args.submission, args.dest, entrypoint=args.entrypoint)
    print(json.dumps(frozen.as_dict(), indent=2))


if __name__ == "__main__":
    _cli()
