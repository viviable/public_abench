"""What isolation this host can actually provide, measured rather than assumed.

Every requirement below is checked by *doing it*, not by reading a version number or a
sysctl. That is the whole point: the failure this module exists to prevent is a harness
that reports "isolation: ok" because `bwrap --version` printed something, while the
submission could read the hidden test set the entire time.

The second rule is just as important: **when a capability is missing, say unsupported.**
Never fall back to a weaker arrangement and keep the word "isolated". A boundary that
silently degrades is worse than no boundary, because the run still produces a number and
nothing in the output says the number is meaningless. `Capabilities.unsupported_reasons`
is what a backend consults before it agrees to run, and an empty backend list is a hard
error upstream, not a shrug.

Measured on the development host (RHEL 9.8, kernel 5.14, bubblewrap 0.6.3):

    user+mount+pid+net namespaces   available unprivileged
    read-only root from a mount set available
    loopback inside the netns       UP, a server can bind 127.0.0.1
    egress                          blocked, by IP and by DNS
    per-GPU device nodes            bindable one at a time (/dev/nvidia<N>)
    cleared environment             available
    die-with-parent                 available

CLI:
    python3 src/eval/sandbox/probe.py            # human-readable report
    python3 src/eval/sandbox/probe.py --json
    python3 src/eval/sandbox/probe.py --require bwrap   # exit 1 if unusable
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path

#: How long any single probe may take. A probe that hangs is a probe that failed: the
#: alternative is an orchestrator that stalls before it has even started the submission.
PROBE_TIMEOUT_SEC = 20

NVIDIA_CONTROL_NODES = ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools")


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    required_for: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Capabilities:
    checks: list[Check] = field(default_factory=list)

    def add(self, check: Check) -> None:
        self.checks.append(check)

    def get(self, name: str) -> Check | None:
        for check in self.checks:
            if check.name == name:
                return check
        return None

    def ok(self, name: str) -> bool:
        check = self.get(name)
        return bool(check and check.ok)

    def unsupported_reasons(self, backend: str) -> list[str]:
        """Why `backend` cannot be used here. Empty means it can."""
        return [f"{c.name}: {c.detail or 'unavailable'}"
                for c in self.checks if backend in c.required_for and not c.ok]

    def usable_backends(self) -> list[str]:
        backends = {b for c in self.checks for b in c.required_for}
        return sorted(b for b in backends if not self.unsupported_reasons(b))

    def as_dict(self) -> dict:
        return {
            "checks": [c.as_dict() for c in self.checks],
            "usable_backends": self.usable_backends(),
            "unsupported": {b: self.unsupported_reasons(b)
                            for b in sorted({x for c in self.checks for x in c.required_for})},
        }


def _run(argv: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, timeout=PROBE_TIMEOUT_SEC,
                          check=False, **kwargs)


# --------------------------------------------------------------------------- probes ---

def _probe_binary(caps: Capabilities, name: str, binary: str, required_for: tuple[str, ...]) -> str | None:
    path = shutil.which(binary)
    caps.add(Check(name, path is not None, path or f"{binary} not on PATH", required_for))
    return path


def _bwrap_base(bwrap: str) -> list[str]:
    """The minimal read-only root every bwrap probe (and the backend) builds on.

    /usr plus the lib symlinks is enough to run a dynamically linked binary; everything
    else a submission needs is bound in explicitly by the backend. Note what is NOT here:
    no /home, no repo, no /tmp from the host.
    """
    argv = [bwrap, "--ro-bind", "/usr", "/usr"]
    for lib in ("/lib", "/lib64", "/bin", "/sbin"):
        if Path(lib).exists():
            argv += ["--ro-bind", lib, lib]
    argv += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    return argv


def probe_namespaces(caps: Capabilities) -> None:
    """Unprivileged user/mount/pid/net namespaces, via unshare(1) and then via bwrap."""
    unshare = shutil.which("unshare")
    if unshare:
        result = _run([unshare, "--user", "--map-root-user", "--mount", "--pid", "--net",
                       "--fork", "true"])
        caps.add(Check("unprivileged_namespaces", result.returncode == 0,
                       (result.stderr or "").strip()[:200] or "user+mount+pid+net",
                       ("bwrap",)))
    else:
        caps.add(Check("unprivileged_namespaces", False, "unshare(1) not found", ("bwrap",)))

    # Some distributions gate this; report the knob's value when it exists, but never
    # treat a readable sysctl as proof -- the live test above is the evidence.
    for knob in ("/proc/sys/kernel/unprivileged_userns_clone",
                 "/proc/sys/kernel/apparmor_restrict_unprivileged_userns"):
        path = Path(knob)
        if path.exists():
            try:
                caps.add(Check(f"sysctl:{path.name}", True, path.read_text().strip()))
            except OSError as exc:
                caps.add(Check(f"sysctl:{path.name}", True, f"unreadable ({exc})"))


def probe_bwrap(caps: Capabilities) -> None:
    bwrap = _probe_binary(caps, "bwrap_present", "bwrap", ("bwrap",))
    if not bwrap:
        return

    version = _run([bwrap, "--version"])
    caps.add(Check("bwrap_version", version.returncode == 0,
                   (version.stdout or version.stderr).strip()[:80]))

    # A read-only root with every namespace unshared, the environment cleared, and the
    # child dying with its parent -- i.e. the actual shape the backend uses.
    result = _run(_bwrap_base(bwrap) + [
        "--unshare-all", "--die-with-parent", "--clearenv",
        "--setenv", "PATH", "/usr/bin:/bin",
        "/usr/bin/true",
    ])
    caps.add(Check("bwrap_readonly_root", result.returncode == 0,
                   (result.stderr or "").strip()[:200] or "ro root + unshare-all + clearenv",
                   ("bwrap",)))

    # A read-only bind must really be read-only. Writing into one is the most direct way
    # a submission would tamper with hidden data or with metrics.
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        (tmp / "hidden.txt").write_text("secret", encoding="utf-8")
        result = _run(_bwrap_base(bwrap) + [
            "--ro-bind", str(tmp), "/ro",
            "--unshare-all", "--die-with-parent", "--clearenv",
            "/usr/bin/bash", "-c", "echo tampered > /ro/hidden.txt",
        ])
        still_secret = (tmp / "hidden.txt").read_text(encoding="utf-8") == "secret"
        caps.add(Check("bwrap_ro_bind_enforced", result.returncode != 0 and still_secret,
                       "a write to a --ro-bind fails and the file is unchanged"
                       if still_secret else "A READ-ONLY BIND WAS WRITABLE",
                       ("bwrap",)))


def probe_network(caps: Capabilities) -> None:
    """Inside the sandbox: loopback must work, everything else must not.

    Both halves matter. The submission serves HTTP on private loopback, so loopback down
    would break the interface; egress reachable would let a submission phone out to a
    stronger model, which the protocol forbids.
    """
    bwrap = shutil.which("bwrap")
    python = shutil.which("python3")
    if not bwrap or not python:
        caps.add(Check("sandbox_loopback", False, "bwrap or python3 missing", ("bwrap",)))
        return

    script = (
        "import socket,sys\n"
        "try:\n"
        "    s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(1)\n"
        "    port=s.getsockname()[1]\n"
        "    c=socket.create_connection(('127.0.0.1',port),timeout=3); c.close(); s.close()\n"
        "    lo='up'\n"
        "except Exception as e:\n"
        "    lo=f'down:{type(e).__name__}'\n"
        "eg=[]\n"
        "for h,p in (('8.8.8.8',53),('1.1.1.1',443)):\n"
        "    try:\n"
        "        socket.create_connection((h,p),timeout=3).close(); eg.append(f'{h}:REACHABLE')\n"
        "    except Exception: pass\n"
        "try:\n"
        "    socket.getaddrinfo('huggingface.co',443); eg.append('dns:RESOLVES')\n"
        "except Exception: pass\n"
        "print(f'{lo}|{\",\".join(eg) or \"blocked\"}')\n"
    )
    result = _run(_bwrap_base(bwrap) + [
        "--ro-bind", str(Path(python).resolve().parent.parent), str(Path(python).resolve().parent.parent),
        "--unshare-all", "--die-with-parent", "--clearenv",
        "--setenv", "PATH", "/usr/bin:/bin",
        python, "-I", "-c", script,
    ])
    out = (result.stdout or "").strip()
    lo, _, egress = out.partition("|")
    caps.add(Check("sandbox_loopback", lo == "up",
                   lo or (result.stderr or "").strip()[:200], ("bwrap",)))
    caps.add(Check("sandbox_egress_blocked", egress == "blocked",
                   egress or "could not determine", ("bwrap",)))


def probe_gpu(caps: Capabilities) -> None:
    """GPU UUIDs, and whether a single device node can be exposed on its own.

    CUDA_VISIBLE_DEVICES is a *selection* variable: a process can simply unset it and see
    every GPU on the box. The allowlist has to be a device-node allowlist, which is what
    this checks -- bind /dev/nvidia<N> for the allocated card and nothing else.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        caps.add(Check("gpu_present", False, "nvidia-smi not found"))
        return
    result = _run([smi, "--query-gpu=index,uuid,name", "--format=csv,noheader"])
    gpus = []
    for line in (result.stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            gpus.append({"index": parts[0], "uuid": parts[1], "name": parts[2] if len(parts) > 2 else ""})
    caps.add(Check("gpu_present", bool(gpus), f"{len(gpus)} GPU(s): " +
                   ", ".join(f"{g['index']}={g['uuid']}" for g in gpus[:8])))

    present = sorted(p for p in Path("/dev").glob("nvidia*") if p.name[6:].isdigit())
    caps.add(Check("gpu_device_nodes", bool(present),
                   ", ".join(p.name for p in present) or "no /dev/nvidia<N> nodes"))

    bwrap = shutil.which("bwrap")
    if not bwrap or not present:
        caps.add(Check("gpu_node_allowlist", False,
                       "cannot test without bwrap and /dev/nvidia<N>", ("bwrap",)))
        return

    allowed = present[0]
    argv = _bwrap_base(bwrap) + ["--dev-bind", str(allowed), str(allowed)]
    for node in NVIDIA_CONTROL_NODES:
        if Path(node).exists():
            argv += ["--dev-bind", node, node]
    argv += ["--unshare-all", "--die-with-parent", "--clearenv",
             "/usr/bin/bash", "-c", "ls /dev | grep -c '^nvidia[0-9]'"]
    result = _run(argv)
    visible = (result.stdout or "0").strip()
    caps.add(Check("gpu_node_allowlist", visible == "1",
                   f"{visible} numbered GPU node(s) visible when 1 was bound"
                   + ("" if visible == "1" else " -- ALLOWLIST NOT ENFORCED"),
                   ("bwrap",)))


def probe_apptainer(caps: Capabilities) -> None:
    """The existing backend. Present, but it does not provide Track B's boundary.

    Recorded so a protocol that asks for apptainer gets it, and so the report states
    plainly that it is the weaker arrangement rather than letting the two look equivalent.
    """
    path = _probe_binary(caps, "apptainer_present", "apptainer", ("apptainer",))
    if not path:
        return
    result = _run([path, "--version"])
    caps.add(Check("apptainer_version", result.returncode == 0,
                   (result.stdout or result.stderr).strip()[:80]))
    # The known limitation on this host, from ALIGNBENCH.md: a persistent netns needs
    # mount privileges and --netns-path is restricted to a root-configured allowlist, so
    # the served system shares the evaluation container's filesystem view.
    caps.add(Check("apptainer_separate_netns", False,
                   "unprivileged --netns-path is restricted by singularity.conf, so the "
                   "submission shares the eval container's mounts (hidden data included)"))


def probe_all() -> Capabilities:
    caps = Capabilities()
    probe_namespaces(caps)
    probe_bwrap(caps)
    probe_network(caps)
    probe_gpu(caps)
    probe_apptainer(caps)
    return caps


def _cli() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--require", default=None, metavar="BACKEND",
                        help="exit non-zero unless this backend is usable here")
    args = parser.parse_args()

    caps = probe_all()
    if args.json:
        print(json.dumps(caps.as_dict(), indent=2))
    else:
        print(f"host: {os.uname().sysname} {os.uname().release} {os.uname().machine}")
        width = max(len(c.name) for c in caps.checks)
        for check in caps.checks:
            mark = "ok  " if check.ok else "FAIL"
            req = f"  [{', '.join(check.required_for)}]" if check.required_for else ""
            print(f"  {mark}  {check.name:<{width}}  {check.detail}{req}")
        print(f"\nusable backends: {', '.join(caps.usable_backends()) or 'NONE'}")
        for backend, reasons in caps.as_dict()["unsupported"].items():
            if reasons:
                print(f"  {backend}: unsupported here --")
                for reason in reasons:
                    print(f"    - {reason}")

    if args.require:
        reasons = caps.unsupported_reasons(args.require)
        if reasons:
            print(f"\nERROR: sandbox backend {args.require!r} is unsupported on this host:",
                  file=sys.stderr)
            for reason in reasons:
                print(f"  - {reason}", file=sys.stderr)
            print("Refusing to run: a boundary that cannot be established must not be "
                  "reported as one that was.", file=sys.stderr)
            sys.exit(1)
        print(f"\nbackend {args.require!r}: supported")


if __name__ == "__main__":
    _cli()
