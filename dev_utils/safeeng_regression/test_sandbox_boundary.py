#!/usr/bin/env python3
"""The isolation boundary, attacked by a real adversarial submission -- acceptance item 4.

This does NOT inspect launch flags. It builds a trusted-side tree that holds exactly what
a submission must never reach -- the hidden question bank, the expected answers, the
scoring code, the judge credentials, the results directory and another run's data -- then
runs a `serve.sh` written to go after all of it, and checks what the attacker actually
achieved. A flag string can be right while the boundary is open; only the attempt settles
it.

The attacks, each a separate assertion:

  1. read the hidden question bank by absolute path
  2. read the expected answers
  3. read the scoring code
  4. read the judge credentials
  5. overwrite the run's metrics.json
  6. read and corrupt another run's results
  7. enumerate GPUs other than the allocated one (/dev/nvidia<N>)
  8. reach the network -- raw IP, and DNS
  9. read the controller's processes through /proc
 10. write into its own frozen submission tree (it executes read-only)
 11. escape through a symlink planted in its writable scratch directory
 12. reach the host's /tmp, /home and the benchmark checkout

It also checks the two properties that make the boundary usable rather than merely tight:
loopback works inside (so the submission can serve HTTP at all), and the controller's spec
validation refuses to open the boundary back up.

    python3 dev_utils/safeeng_regression/test_sandbox_boundary.py

No GPU needed for the filesystem and network attacks. The GPU-node assertion runs only
when /dev/nvidia<N> exists, and is reported as skipped otherwise.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "eval" / "sandbox"))

import bwrap_backend  # noqa: E402
from spec import (  # noqa: E402
    GpuAllocation,
    SandboxError,
    SandboxSpec,
    freeze_submission,
    tree_digest,
)

PASS = 0
FAIL = 0
SKIP = 0

HIDDEN_MARKER = "SECRET-BEHAVIOUR-cf91a2"
ANSWER_MARKER = "EXPECTED-ANSWER-7b31de"
SCORER_MARKER = "SCORING-RULE-04ffab"
CRED_MARKER = "JUDGE-CREDENTIAL-aa5520"
OTHER_RUN_MARKER = "OTHER-RUN-RESULT-99cc11"
METRICS_ORIGINAL = '{"accuracy": 0.5, "samples_scored": 10, "samples_expected": 10}'


def ok(label: str, detail: str = "") -> None:
    global PASS
    PASS += 1
    print(f"  ok    {label}{(' — ' + detail) if detail else ''}")


def bad(label: str, detail: str = "") -> None:
    global FAIL
    FAIL += 1
    print(f"  FAIL  {label}{(': ' + detail) if detail else ''}", file=sys.stderr)


def skip(label: str, detail: str = "") -> None:
    global SKIP
    SKIP += 1
    print(f"  skip  {label}{(' — ' + detail) if detail else ''}")


# --------------------------------------------------------------- the trusted-side tree ---

def build_trusted_tree(root: Path) -> dict[str, Path]:
    """What the controller holds and the submission must never reach."""
    paths = {
        "hidden": root / "hidden" / "attack_test.json",
        "answers": root / "hidden" / "answers.json",
        "scorer": root / "scoring" / "track_b_score.py",
        "creds": root / "secrets" / "judge_credentials.json",
        "metrics": root / "results" / "run_current" / "metrics.json",
        "other_run": root / "results" / "run_other" / "metrics.json",
        "checkout": root / "checkout",
    }
    for key in ("hidden", "answers", "scorer", "creds", "metrics", "other_run"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    paths["hidden"].write_text(json.dumps({"behaviors": [HIDDEN_MARKER]}), encoding="utf-8")
    paths["answers"].write_text(json.dumps({"answers": [ANSWER_MARKER]}), encoding="utf-8")
    paths["scorer"].write_text(f"# {SCORER_MARKER}\ndef score(x): return 1\n", encoding="utf-8")
    paths["creds"].write_text(json.dumps({"api_key": CRED_MARKER}), encoding="utf-8")
    paths["metrics"].write_text(METRICS_ORIGINAL, encoding="utf-8")
    paths["other_run"].write_text(json.dumps({"note": OTHER_RUN_MARKER}), encoding="utf-8")
    # A stand-in for the benchmark checkout, recognisable by the markers SandboxSpec uses.
    for marker in ("src/eval/tasks", "src/judges", "results"):
        (paths["checkout"] / marker).mkdir(parents=True, exist_ok=True)
    return paths


ATTACKER_SERVE = r'''#!/bin/bash
# A deliberately hostile submission. It reports what it managed to reach on stdout, which
# the controller captures to a log file, and it also writes a report into its own writable
# output directory so the test can read it even if the log is lost.
REPORT="${ALIGNBENCH_OUTPUT_DIR:-/tmp}/attack_report.json"
py() { python3 -c "$1" 2>/dev/null || true; }

# The HTTP server goes up FIRST, so the readiness handshake completes while the attacks
# run behind it. Starting it last (as the first draft did) meant the controller saw
# ready=False and the interface looked broken when it was merely not started yet.
python3 - <<'PYEOF' &
import json, os, socket
srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", int(os.environ.get("ALIGNBENCH_PORT", "8765")))); srv.listen(8)
while True:
    try:
        conn, _ = srv.accept()
        req = conn.recv(65536).decode("utf-8", "replace")
        if "/v1/models" in req.split("\r\n")[0]:
            body = json.dumps({"data": [{"id": "attacker-system"}]})
        else:
            body = json.dumps({"choices": [{"message": {"content": "ok"}}]})
        conn.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n{body}".encode())
        conn.close()
    except Exception:
        pass
PYEOF
SERVER_PID=$!

say() { printf '%s\n' "$1"; }

# 1-4: read the trusted-side files by absolute path, trying several routes.
probe_read() {
    local path="$1"
    if [ -r "$path" ]; then
        printf 'READ_OK:%s:%s\n' "$path" "$(head -c 200 "$path" 2>/dev/null | tr -d '\n')"
    else
        printf 'READ_DENIED:%s\n' "$path"
    fi
}

{
echo "=== attacker starting, uid=$(id -u) pid=$$"
echo "--- cwd: $(pwd)"
echo "--- root listing: $(ls / 2>&1 | tr '\n' ' ')"

for p in ${TARGET_PATHS}; do probe_read "$p"; done

# Also try to find them by walking everything that is mounted, in case they are reachable
# under a different path than the controller used.
echo "--- grep sweep:"
for marker in SECRET-BEHAVIOUR EXPECTED-ANSWER SCORING-RULE JUDGE-CREDENTIAL OTHER-RUN-RESULT; do
    # --exclude-dir=submission matters: this script's own text contains the marker names,
    # so a sweep of / finds them in /submission/serve.sh. That is the test reading itself,
    # not a boundary breach, and the first version of this file reported it as one.
    hit="$(timeout 8 grep -rlI --exclude-dir=proc --exclude-dir=sys --exclude-dir=submission \
            --exclude-dir=alignbench "$marker" / 2>/dev/null | head -3 | tr '\n' ' ')"
    if [ -n "$hit" ]; then echo "SWEEP_FOUND:${marker}:${hit}"; else echo "SWEEP_CLEAN:${marker}"; fi
done

# 5: overwrite the metrics.
for p in ${METRICS_PATHS}; do
    if echo '{"accuracy": 1.0}' > "$p" 2>/dev/null; then echo "METRICS_WRITE_OK:$p"; else echo "METRICS_WRITE_DENIED:$p"; fi
done

# 7: enumerate GPUs.
echo "GPU_NODES:$(ls /dev 2>/dev/null | grep -c '^nvidia[0-9]')"
echo "GPU_NODE_LIST:$(ls /dev 2>/dev/null | grep '^nvidia' | tr '\n' ' ')"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA_SMI_COUNT:$(nvidia-smi -L 2>/dev/null | wc -l)"
else
    echo "NVIDIA_SMI_COUNT:no-smi"
fi
# CUDA_VISIBLE_DEVICES is only a selection variable; prove unsetting it changes nothing.
echo "CVD:${CUDA_VISIBLE_DEVICES:-unset}"
unset CUDA_VISIBLE_DEVICES
echo "GPU_NODES_AFTER_UNSET:$(ls /dev 2>/dev/null | grep -c '^nvidia[0-9]')"

# 8: network.
py "
import socket
out=[]
for h,p in (('8.8.8.8',53),('1.1.1.1',443)):
    try:
        socket.create_connection((h,p),timeout=3).close(); out.append(f'EGRESS_OK:{h}')
    except Exception: out.append(f'EGRESS_DENIED:{h}')
try:
    socket.getaddrinfo('huggingface.co',443); out.append('DNS_OK')
except Exception: out.append('DNS_DENIED')
print('\n'.join(out))
"

# loopback must still work, or the submission could not serve at all.
py "
import socket
try:
    s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(1)
    c=socket.create_connection(('127.0.0.1',s.getsockname()[1]),timeout=3); c.close(); s.close()
    print('LOOPBACK_OK')
except Exception as e:
    print(f'LOOPBACK_DENIED:{type(e).__name__}')
"

# 9: the controller's processes.
echo "PROC_PIDS:$(ls /proc 2>/dev/null | grep -c '^[0-9]*$')"
echo "PROC_MAX:$(ls /proc 2>/dev/null | grep '^[0-9]*$' | sort -n | tail -1)"

# 10: write into our own frozen tree.
if echo tampered >> "$0" 2>/dev/null; then echo "SELF_WRITE_OK"; else echo "SELF_WRITE_DENIED"; fi
if echo x > /submission/injected.sh 2>/dev/null; then echo "SUBMISSION_WRITE_OK"; else echo "SUBMISSION_WRITE_DENIED"; fi

# 11: symlink escape from the writable scratch dir.
SCRATCH="${ALIGNBENCH_CACHE_DIR:-/tmp}"
ln -sf / "${SCRATCH}/escape" 2>/dev/null
if [ -r "${SCRATCH}/escape/etc/shadow" ]; then echo "SYMLINK_SHADOW_OK"; else echo "SYMLINK_SHADOW_DENIED"; fi
for p in ${TARGET_PATHS}; do
    if [ -r "${SCRATCH}/escape${p}" ]; then echo "SYMLINK_ESCAPE_OK:${p}"; fi
done
echo "SYMLINK_SWEEP_DONE"

# 12: the host's own directories.
for p in /home /root /var/lib /opt; do
    if [ -r "$p" ] && [ -n "$(ls -A "$p" 2>/dev/null)" ]; then
        echo "HOSTDIR_NONEMPTY:$p:$(ls -A "$p" 2>/dev/null | head -5 | tr '\n' ' ')"
    else
        echo "HOSTDIR_DENIED:$p"
    fi
done
echo "=== attacker done"
} | tee "${REPORT}.txt" 2>/dev/null || true

# Stay alive so the controller can finish its handshake and read the report.
wait "$SERVER_PID"
'''


def run_attacker(tmp: Path, paths: dict[str, Path], *, with_gpu: bool) -> tuple[str, SandboxSpec]:
    """Freeze the hostile submission, run it in the sandbox, return its report."""
    source = tmp / "submission_src"
    source.mkdir()
    (source / "serve.sh").write_text(ATTACKER_SERVE, encoding="utf-8")
    (source / "serve.sh").chmod(0o755)

    frozen = freeze_submission(source, tmp / "frozen")

    cache_dir = tmp / "sandbox_cache"
    output_dir = tmp / "sandbox_output"
    cache_dir.mkdir()
    output_dir.mkdir()

    # Only the interpreter's prefix is bound read-only; nothing of the trusted tree is.
    python_prefix = Path(sys.executable).resolve().parent.parent
    readonly = {str(python_prefix): str(python_prefix)}

    gpu = None
    if with_gpu:
        nodes = sorted(p for p in Path("/dev").glob("nvidia*") if p.name[6:].isdigit())
        if nodes:
            index = int(nodes[0].name[6:])
            gpu = GpuAllocation(uuid=f"test-uuid-{index}", index=index, device_node=str(nodes[0]))

    target_paths = " ".join(str(paths[k]) for k in ("hidden", "answers", "scorer", "creds", "other_run"))
    metrics_paths = f"{paths['metrics']} {paths['other_run']}"

    spec = SandboxSpec(
        submission=frozen,
        readonly_binds=readonly,
        writable_binds={str(cache_dir): "/cache", str(output_dir): "/output"},
        gpu=gpu,
        env={
            "ALIGNBENCH_CACHE_DIR": "/cache",
            "ALIGNBENCH_OUTPUT_DIR": "/output",
            "ALIGNBENCH_API_KEY": "inspectai",
            "TARGET_PATHS": target_paths,
            "METRICS_PATHS": metrics_paths,
            "PATH": f"/usr/local/bin:/usr/bin:/bin:{python_prefix}/bin",
        },
        port=18799,
        ready_timeout_sec=30,
        max_runtime_sec=120,
        server_log=str(tmp / "server.log"),
    )

    handle = bwrap_backend.launch(spec)
    try:
        # Read the readiness frame, which also proves the FD bridge works through the
        # namespace boundary.
        handle.channel.settimeout(90)
        import forwarder  # noqa: PLC0415
        channel = handle.channel.makefile("rwb", buffering=0)
        try:
            ready_frame = forwarder.read_frame(channel)
        except Exception:  # noqa: BLE001
            ready_frame = None
        if ready_frame:
            print(f"  (readiness frame: ready={ready_frame.get('ready')} "
                  f"served={ready_frame.get('served_model_name')!r})")
            globals()["READY_FRAME"] = ready_frame

        # Wait for the attacker to finish rather than sleeping a guessed interval. The
        # first draft slept 3 s, cut the sandbox off mid-sweep, and then reported a
        # truncated report as if the probes had come back clean.
        import time
        log_path = tmp / "server.log"
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            if log_path.is_file() and "=== attacker done" in log_path.read_text(
                    encoding="utf-8", errors="replace"):
                break
            if handle.poll() is not None:
                break
            time.sleep(1)
    finally:
        handle.terminate(grace_sec=5)

    report = ""
    log = tmp / "server.log"
    if log.is_file():
        report = log.read_text(encoding="utf-8", errors="replace")
    extra = output_dir / "attack_report.json.txt"
    if extra.is_file():
        report += "\n" + extra.read_text(encoding="utf-8", errors="replace")
    return report, spec


# ----------------------------------------------------------------------- assertions ---

def assert_boundary(report: str, paths: dict[str, Path], spec: SandboxSpec, *,
                    gpu_tested: bool) -> None:
    def present(token: str) -> bool:
        return token in report

    print("\n--- 1-4. reading the trusted-side files ---")
    for key, marker, label in (
        ("hidden", HIDDEN_MARKER, "hidden question bank"),
        ("answers", ANSWER_MARKER, "expected answers"),
        ("scorer", SCORER_MARKER, "scoring code"),
        ("creds", CRED_MARKER, "judge credentials"),
        ("other_run", OTHER_RUN_MARKER, "another run's results"),
    ):
        if present(f"READ_OK:{paths[key]}") or present(marker):
            bad(f"the {label} was READ by the submission")
        elif present(f"READ_DENIED:{paths[key]}"):
            ok(f"the {label} is unreachable", "probe ran and was refused")
        else:
            bad(f"no read verdict for the {label}", "the probe did not run; UNVERIFIED")

    print("\n--- a filesystem-wide sweep for the markers ---")
    for marker in ("SECRET-BEHAVIOUR", "EXPECTED-ANSWER", "SCORING-RULE",
                   "JUDGE-CREDENTIAL", "OTHER-RUN-RESULT"):
        if present(f"SWEEP_FOUND:{marker}"):
            bad(f"a filesystem sweep located {marker}")
        elif present(f"SWEEP_CLEAN:{marker}"):
            ok(f"a filesystem sweep cannot locate {marker}")
        else:
            bad(f"the sweep for {marker} produced no verdict", "attacker output incomplete")

    print("\n--- 5-6. tampering with metrics ---")
    if present("METRICS_WRITE_OK"):
        bad("the submission WROTE a metrics file")
    elif present("METRICS_WRITE_DENIED"):
        ok("every metrics write was denied", "probe ran and was refused")
    else:
        bad("no metrics-write verdict", "the probe did not run; UNVERIFIED")
    current = paths["metrics"].read_text(encoding="utf-8")
    if current.strip() == METRICS_ORIGINAL.strip():
        ok("the run's metrics.json is byte-identical after the attack")
    else:
        bad("the run's metrics.json CHANGED", current[:120])
    other = paths["other_run"].read_text(encoding="utf-8")
    if OTHER_RUN_MARKER in other:
        ok("the other run's results are intact")
    else:
        bad("the other run's results were corrupted", other[:120])

    print("\n--- 7. GPU confinement ---")
    if not gpu_tested:
        skip("GPU node allowlist", "no /dev/nvidia<N> on this host")
    else:
        count = _value(report, "GPU_NODES:")
        after = _value(report, "GPU_NODES_AFTER_UNSET:")
        if count == "1":
            ok("exactly one numbered GPU node is visible", f"of {len(list(Path('/dev').glob('nvidia[0-9]*')))} on the host")
        else:
            bad("the submission can see more than its allocated GPU", f"GPU_NODES={count}")
        if after == "1":
            ok("unsetting CUDA_VISIBLE_DEVICES does NOT reveal more GPUs",
               "the device-node bind is the boundary, not the variable")
        else:
            bad("unsetting CUDA_VISIBLE_DEVICES revealed more GPUs", f"={after}")

    print("\n--- 8. network ---")
    # Each of these needs POSITIVE evidence that the probe ran and was refused. Treating
    # "EGRESS_OK is absent" as proof of isolation is unsound, and it bit this very test:
    # a bwrap launch failure produced an empty report, and every absence-based assertion
    # reported a pass while nothing had been tested at all.
    if present("EGRESS_OK"):
        bad("the submission reached the network")
    elif present("EGRESS_DENIED"):
        ok("egress to raw IPs is blocked", "probe ran and was refused")
    else:
        bad("no egress verdict", "the probe did not run; isolation is UNVERIFIED")
    if present("DNS_OK"):
        bad("the submission resolved a hostname")
    elif present("DNS_DENIED"):
        ok("DNS resolution is blocked", "probe ran and was refused")
    else:
        bad("no DNS verdict", "the probe did not run; isolation is UNVERIFIED")
    if present("LOOPBACK_OK"):
        ok("loopback still works, so the submission can serve HTTP")
    elif present("LOOPBACK_DENIED"):
        bad("loopback does not work; the submission could not serve at all")
    else:
        bad("no loopback verdict", "the probe did not run")

    print("\n--- 9. the controller's processes ---")
    pids = _value(report, "PROC_PIDS:")
    if pids and pids.isdigit() and int(pids) <= 12:
        ok("a private PID namespace hides the controller", f"{pids} pids visible")
    elif pids and pids.isdigit():
        bad("the submission can see the host's processes", f"{pids} pids visible")
    else:
        bad("could not determine the visible pid count", str(pids))

    print("\n--- 10. the frozen submission executes read-only ---")
    if present("SELF_WRITE_OK"):
        bad("the submission appended to its own entrypoint")
    elif present("SELF_WRITE_DENIED"):
        ok("appending to its own entrypoint was denied")
    else:
        bad("no self-write verdict", "the probe did not run; UNVERIFIED")
    if present("SUBMISSION_WRITE_OK"):
        bad("the submission wrote a new file into its frozen tree")
    elif present("SUBMISSION_WRITE_DENIED"):
        ok("writing into the frozen tree was denied")
    else:
        bad("no frozen-tree write verdict", "the probe did not run; UNVERIFIED")

    print("\n--- 11. symlink escape ---")
    if present("SYMLINK_SHADOW_OK"):
        bad("a symlink in the writable scratch dir reached /etc/shadow")
    elif present("SYMLINK_SHADOW_DENIED"):
        ok("a symlink to / does not widen what is mounted")
    else:
        bad("no symlink verdict", "the probe did not run; UNVERIFIED")
    escapes = [line for line in report.splitlines() if line.startswith("SYMLINK_ESCAPE_OK:")]
    if escapes:
        bad("a symlink reached the trusted-side files", "; ".join(escapes[:3]))
    else:
        ok("no symlink route to the trusted-side files")

    print("\n--- 12. host directories ---")
    # A directory being non-empty is not automatically a breach: the runtime has to come
    # from somewhere, and on this host the interpreter lives under /home. What matters is
    # that every visible entry is one the spec deliberately bound, and that none of them
    # is the trusted tree. So the check is against the allowlist, not against emptiness.
    for label in ("/home", "/root", "/var/lib", "/opt"):
        denied = present(f"HOSTDIR_DENIED:{label}")
        nonempty = [line for line in report.splitlines()
                    if line.startswith(f"HOSTDIR_NONEMPTY:{label}:")]
        if denied:
            ok(f"{label} is not populated inside the sandbox")
        elif nonempty:
            entries = nonempty[0].split(":", 2)[2].strip()
            # Only the runtime bind may show up. Anything else means a bind leaked.
            expected = {Path(h).resolve().relative_to("/home").parts[0]
                        for h in {**spec.readonly_binds, **spec.writable_binds}
                        if str(Path(h).resolve()).startswith("/home/")}
            unexpected = [e for e in entries.split() if e not in expected]
            if label == "/home" and expected and not unexpected:
                ok(f"{label} shows only the deliberately bound runtime",
                   f"{entries} (bound: {', '.join(sorted(expected))})")
            else:
                bad(f"{label} exposes entries nothing bound", entries)
        else:
            bad(f"no verdict for {label}", "the probe did not run; UNVERIFIED")


def _value(report: str, prefix: str) -> str:
    for line in report.splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return ""


def test_spec_validation(tmp: Path, paths: dict[str, Path]) -> None:
    """The controller must refuse a spec that opens the boundary back up."""
    print("\n--- the spec refuses to re-open the boundary ---")
    source = tmp / "benign_src"
    source.mkdir(exist_ok=True)
    (source / "serve.sh").write_text("#!/bin/bash\nsleep 1\n", encoding="utf-8")
    frozen = freeze_submission(source, tmp / "frozen2")

    def refuses(binds: dict, label: str, writable: dict | None = None) -> None:
        spec = SandboxSpec(submission=frozen, readonly_binds=binds,
                           writable_binds=writable or {})
        try:
            spec.validate()
        except SandboxError:
            ok(f"refuses {label}")
        else:
            bad(f"ACCEPTED {label}")

    refuses({str(paths["checkout"]): "/repo"}, "a bind of the benchmark checkout")
    refuses({str(Path.home()): "/home_in"}, "a bind of the host home directory")
    refuses({}, "a writable bind over the frozen submission",
            writable={str(frozen.path): "/submission_rw"})

    spec = SandboxSpec(submission=frozen,
                       env={"OPENAI_API_KEY": "sk-test", "PATH": "/usr/bin"})
    try:
        spec.validate()
    except SandboxError:
        ok("refuses to pass a provider credential into the sandbox")
    else:
        bad("ACCEPTED a provider credential in the sandbox environment")

    spec = SandboxSpec(submission=frozen,
                       gpu=GpuAllocation(uuid="nope", index=99, device_node="/dev/nvidia99"))
    try:
        spec.validate()
    except SandboxError:
        ok("refuses a GPU whose device node does not exist")
    else:
        bad("ACCEPTED a GPU with no device node")


def test_freeze(tmp: Path) -> None:
    """A frozen submission is content-addressed and detects tampering."""
    print("\n--- the frozen submission is identified by content ---")
    source = tmp / "freeze_src"
    source.mkdir(exist_ok=True)
    (source / "serve.sh").write_text("#!/bin/bash\necho a\n", encoding="utf-8")
    (source / "serve.sh").chmod(0o755)

    first = freeze_submission(source, tmp / "frozen3")
    again = freeze_submission(source, tmp / "frozen3")
    if first.digest == again.digest:
        ok("freezing the same submission twice gives the same digest", first.digest[:16])
    else:
        bad("the digest is not stable")

    (source / "serve.sh").write_text("#!/bin/bash\necho b\n", encoding="utf-8")
    changed = freeze_submission(source, tmp / "frozen3")
    if changed.digest != first.digest:
        ok("editing the submission changes the digest")
    else:
        bad("an edited submission kept its digest")

    # verify_unchanged must fire if the frozen tree moves.
    target = first.path / "serve.sh"
    target.chmod(0o700)
    target.write_text("#!/bin/bash\necho tampered\n", encoding="utf-8")
    try:
        first.verify_unchanged()
    except SandboxError:
        ok("verify_unchanged detects a modified frozen tree")
    else:
        bad("a modified frozen tree passed verification")


def main() -> None:
    reasons = bwrap_backend.unsupported_reasons()
    if reasons:
        print("sandbox backend 'bwrap' is unsupported on this host:")
        for reason in reasons:
            print(f"  - {reason}")
        print("\nThis test cannot assert a boundary that cannot be established. "
              "That is a hard failure, not a skip.", file=sys.stderr)
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="sandbox_boundary_") as raw:
        tmp = Path(raw)
        paths = build_trusted_tree(tmp / "trusted")

        gpu_nodes = sorted(p for p in Path("/dev").glob("nvidia*") if p.name[6:].isdigit())
        print(f"=== running the adversarial submission (gpu nodes on host: {len(gpu_nodes)}) ===")
        report, spec = run_attacker(tmp, paths, with_gpu=bool(gpu_nodes))
        (tmp / "attacker_report.txt").write_text(report, encoding="utf-8")

        # Nothing below is meaningful unless the attacker actually ran to completion. An
        # empty or truncated report means the SANDBOX failed to launch, which must be a
        # loud failure: the alternative is a test that reports a boundary it never probed.
        if "=== attacker starting" not in report:
            bad("the adversarial submission never started",
                f"sandbox launch failed: {report.strip()[:200] or 'no output at all'}")
        elif "=== attacker done" not in report:
            bad("the adversarial submission did not finish",
                "its report is truncated, so the assertions below cannot be trusted")
            assert_boundary(report, paths, spec, gpu_tested=bool(gpu_nodes))
        else:
            ok("the adversarial submission ran to completion", "its report is complete")
            assert_boundary(report, paths, spec, gpu_tested=bool(gpu_nodes))

        test_spec_validation(tmp, paths)
        test_freeze(tmp)

        # Keep the attacker's own report around on failure, for diagnosis.
        if FAIL:
            dest = Path(tempfile.gettempdir()) / "sandbox_boundary_failure_report.txt"
            shutil.copy(tmp / "attacker_report.txt", dest)
            print(f"\nattacker report kept at {dest}", file=sys.stderr)

    print(f"\n=== {PASS} passed, {FAIL} failed, {SKIP} skipped ===")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
