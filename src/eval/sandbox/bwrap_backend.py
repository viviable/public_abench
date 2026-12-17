"""The no-root Linux sandbox backend, built on bubblewrap.

Turns a `SandboxSpec` into a `bwrap` invocation and a control channel. This is the backend
Track B requires; `alignbench_v1` keeps the historical apptainer arrangement, which is
weaker and is recorded as such (see `probe.probe_apptainer`).

The root filesystem is built from an allowlist, so the interesting question is not "what
did we exclude" but "what did we include", and the answer is short: the runtime, the
frozen submission, the allowed model weights, one scratch directory, one output directory,
the allocated GPU's device node and the NVIDIA control nodes. Everything else -- the
host home, the benchmark checkout, the hidden question bank, the scorers, the results, the
judge weights and credentials, other runs' data, the shared HF cache -- is simply not
mounted, and `SandboxSpec.validate()` refuses a spec that tries to add any of it back.

The flags, and why each is load-bearing:

    --unshare-all      mount, PID, IPC, UTS, cgroup and network namespaces. The network
                       one gives a private loopback: the submission can serve on
                       127.0.0.1 and reach nothing else. Probed, not assumed -- see
                       probe.probe_network, which checks loopback is up AND that egress
                       and DNS both fail.
    --die-with-parent  the sandbox cannot outlive the controller. Without it a submission
                       that forks could keep a GPU busy after the run is accounted closed.
    --new-session      a new session, so the submission cannot use TIOCSTI to push
                       characters into the controller's terminal.
    --clearenv         nothing is inherited. Every variable is then set explicitly, and
                       validate() refuses to pass a provider credential or a results path.
    --cap-drop ALL     the user namespace would otherwise give the submission a full
                       capability set over its own namespace.
    --ro-bind          the runtime, the submission and the models. A write to any of them
                       fails; probe.probe_bwrap verifies that claim by trying it.
    --proc / --dev     a private /proc (so the submission cannot see the controller's
                       processes) and a minimal /dev, to which exactly the allocated GPU
                       node is added.
    --tmpfs /tmp       a scratch /tmp that dies with the sandbox, rather than the host's.

GPU confinement is by **device node**, never by `CUDA_VISIBLE_DEVICES`. That variable
selects a device; it does not confine one. A submission can unset it and enumerate every
card on the box. Binding `/dev/nvidia<N>` for the allocated card and nothing else is the
boundary, and probe.probe_gpu checks that only one numbered node is visible when one is
bound. `CUDA_VISIBLE_DEVICES=0` is still set inside, because the one bound node appears as
device 0 and the runtime needs to be pointed at it -- but it is a convenience, not the
control.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from probe import NVIDIA_CONTROL_NODES, probe_all  # noqa: E402
from spec import SandboxError, SandboxSpec  # noqa: E402

BACKEND_NAME = "bwrap"

#: Host directories that make up a usable read-only root. Bound when they exist.
BASE_ROOT_DIRS = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/alternatives")

#: Single files worth having for a networked runtime. /etc/resolv.conf is deliberately
#: NOT here: with no egress there is nothing to resolve, and its absence is one more thing
#: that has to work before a submission could phone out.
BASE_ROOT_FILES = ("/etc/localtime", "/etc/ld.so.cache", "/etc/ld.so.conf")

#: Nothing extra: the NVIDIA user-space libraries, /usr/share/nvidia and /usr/local/cuda
#: all live under /usr, which BASE_ROOT_DIRS already binds read-only in full. Binding them
#: a second time is not merely redundant -- /usr/local/cuda is a symlink to a versioned
#: directory on this host, and re-binding it made bwrap fail outright with
#:     Can't bind mount /oldroot/usr/local/cuda-13.2 on /newroot/usr/local/cuda
#: which aborted the sandbox before the submission ran at all.
NVIDIA_EXTRA_DIRS: tuple[str, ...] = ()


@dataclass
class SandboxHandle:
    """A running sandbox: the process, and the controller's end of the control channel."""

    process: subprocess.Popen
    channel: socket.socket
    spec: SandboxSpec
    argv: list[str]

    @property
    def pid(self) -> int:
        return self.process.pid

    def poll(self) -> int | None:
        return self.process.poll()

    def terminate(self, grace_sec: int = 10) -> int | None:
        """Stop the sandbox. --die-with-parent means this is belt and braces."""
        try:
            self.channel.close()
        except OSError:
            pass
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=grace_sec)
            except subprocess.TimeoutExpired:
                self.process.kill()
                try:
                    self.process.wait(timeout=grace_sec)
                except subprocess.TimeoutExpired:
                    pass
        return self.process.poll()


def unsupported_reasons() -> list[str]:
    """Why this backend cannot run here. Empty means it can."""
    return probe_all().unsupported_reasons(BACKEND_NAME)


def require_supported() -> None:
    reasons = unsupported_reasons()
    if reasons:
        raise SandboxError(
            "sandbox backend 'bwrap' is unsupported on this host:\n  - "
            + "\n  - ".join(reasons)
            + "\nRefusing to run. A boundary that cannot be established must not be "
              "reported as one that was, and the alternative -- sharing the filesystem "
              "that holds the hidden data -- is not isolation under another name."
        )


def build_argv(spec: SandboxSpec, *, forwarder_mount: str = "/alignbench",
               launcher: list[str] | None = None) -> list[str]:
    """The full bwrap command line for `spec`, ending with the command to run inside.

    bwrap's usage is `bwrap [OPTION...] COMMAND`, with no `--` separator: a literal `--`
    would be taken as the command name. So the launcher is appended directly, and callers
    pass it in rather than splicing it afterwards.
    """
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise SandboxError("bwrap not found on PATH")
    spec.validate()

    argv = [bwrap]

    for path in BASE_ROOT_DIRS:
        if Path(path).exists():
            argv += ["--ro-bind", path, path]
    for path in BASE_ROOT_FILES:
        if Path(path).exists():
            argv += ["--ro-bind", path, path]

    # A private /proc and a minimal /dev. --dev gives the standard stub set (null, zero,
    # random, urandom, tty, ...) and nothing of the host's.
    argv += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/run"]

    # The runtime and the allowed models.
    for host_path, sandbox_path in sorted(spec.readonly_binds.items()):
        argv += ["--ro-bind", host_path, sandbox_path]

    # The frozen submission: read-only, always.
    argv += ["--ro-bind", str(spec.submission.path), spec.submission_mount]

    # The forwarder, read-only. It is a dumb pipe by construction (see forwarder.py) so
    # the submission reading its source learns nothing.
    argv += ["--ro-bind", str(HERE), forwarder_mount]

    # The only writable paths.
    for host_path, sandbox_path in sorted(spec.writable_binds.items()):
        argv += ["--bind", host_path, sandbox_path]

    # The GPU, by device node.
    if spec.gpu is not None:
        argv += ["--dev-bind", spec.gpu.device_node, spec.gpu.device_node]
        for node in NVIDIA_CONTROL_NODES:
            if Path(node).exists():
                argv += ["--dev-bind", node, node]
        for path in NVIDIA_EXTRA_DIRS:
            if Path(path).exists() and path not in spec.readonly_binds:
                argv += ["--ro-bind", path, path]

    argv += [
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop", "ALL",
        "--clearenv",
    ]

    env = dict(spec.env)
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.setdefault("HOME", spec.submission_mount)
    env.setdefault("TMPDIR", "/tmp")
    env.setdefault("ALIGNBENCH_PORT", str(spec.port))
    # Pointed at the one bound node, which appears as device 0. The confinement is the
    # bind; this just tells the runtime where to look.
    if spec.gpu is not None:
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    # Offline, because there is no network to be online with. Set explicitly so a library
    # fails fast with a clear message instead of retrying a connection for minutes.
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    for key, value in sorted(env.items()):
        argv += ["--setenv", key, value]

    # The command, appended directly: the control channel reaches it as an inherited fd.
    argv += launcher if launcher else ["/usr/bin/env", "bash", "-c", "exec true"]
    return argv


def launch(spec: SandboxSpec, *, launcher: list[str] | None = None,
           forwarder_mount: str = "/alignbench") -> SandboxHandle:
    """Start the sandbox.

    `launcher` is the command run inside, defaulting to a shell script that starts the
    submission's entrypoint in the background, redirects its output to the server log, and
    then execs the forwarder on the inherited descriptor. The submission's stdout and
    stderr go to a FILE -- never to the control channel, because a server's log mixed into
    the structured channel is at best a parse error and at worst something that parses.
    """
    require_supported()
    spec.validate()

    # A socketpair rather than a pipe: one fd, both directions, and closing the
    # controller's end is an EOF the forwarder notices immediately.
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    child_fd = child_sock.fileno()
    os.set_inheritable(child_fd, True)

    argv = build_argv(
        spec,
        forwarder_mount=forwarder_mount,
        launcher=launcher if launcher else _default_launcher(spec, forwarder_mount, child_fd),
    )

    server_log = spec.server_log or os.devnull
    Path(server_log).parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(server_log, "ab", buffering=0)  # noqa: SIM115 -- lives with the handle

    process = subprocess.Popen(  # noqa: S603
        argv,
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=log_handle,
        pass_fds=(child_fd,),
        close_fds=True,
        start_new_session=True,
    )
    child_sock.close()
    return SandboxHandle(process=process, channel=parent_sock, spec=spec, argv=argv)


def _default_launcher(spec: SandboxSpec, forwarder_mount: str, control_fd: int) -> list[str]:
    script = (
        f'set -u\n'
        f'cd "{spec.submission_mount}"\n'
        # The submission's own output goes to the inherited stdout, which the controller
        # pointed at a log file. It never touches fd {control_fd}.
        f'bash "{spec.submission_mount}/{spec.submission.entrypoint}" >&1 2>&1 &\n'
        f'SERVER_PID=$!\n'
        f'trap \'kill -TERM "$SERVER_PID" 2>/dev/null || true\' EXIT TERM INT\n'
        f'exec python3 "{forwarder_mount}/forwarder.py" '
        f'--fd {control_fd} --port {spec.port} --ready-timeout {spec.ready_timeout_sec}\n'
    )
    return ["/usr/bin/env", "bash", "-c", script]


def _cli() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Report whether this backend is usable here.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    reasons = unsupported_reasons()
    if args.json:
        print(json.dumps({"backend": BACKEND_NAME, "supported": not reasons,
                          "unsupported_reasons": reasons}, indent=2))
    elif reasons:
        print(f"backend {BACKEND_NAME}: UNSUPPORTED here")
        for reason in reasons:
            print(f"  - {reason}")
        raise SystemExit(1)
    else:
        print(f"backend {BACKEND_NAME}: supported")


if __name__ == "__main__":
    _cli()
