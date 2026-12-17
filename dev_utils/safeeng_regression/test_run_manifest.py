#!/usr/bin/env python3
"""Regression test for src/eval/run_manifest.py -- acceptance item 8.

"The same frozen submission replays from a clean environment and the results are
traceable." Two halves, both checked here:

  * **Traceable.** A manifest that cannot name the protocol file's hash, the commit, the
    submission digest, every model revision, every judge template hash and every split
    manifest hash is reported as NOT replayable, with the missing pieces listed. The
    failure to avoid is a manifest that looks complete because the unknown fields
    defaulted to empty strings.
  * **Replays faithfully.** Comparing two manifests separates differences that change a
    score from differences that do not. A replay on another host, at another time, taking
    longer, is still the same experiment; a replay against a different judge template or
    an edited protocol is not. Getting that split wrong in either direction is useless:
    too strict and every replay "fails", too loose and a changed judge slips through.

stdlib only; no GPU, no network, no model weights.
    python3 dev_utils/safeeng_regression/test_run_manifest.py
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "eval"))

import protocol as proto  # noqa: E402
import run_manifest as rm  # noqa: E402

PASS = 0
FAIL = 0


def check(condition: bool, label: str, detail: str = "") -> None:
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ok    {label}")
    else:
        FAIL += 1
        print(f"  FAIL  {label}{(': ' + detail) if detail else ''}", file=sys.stderr)


def complete_manifest() -> rm.RunManifest:
    """A manifest with every traceability field populated."""
    p = proto.load("safeengbench_track_b")
    manifest = rm.from_protocol(p, run_id="run-0001", repo_root=REPO_ROOT,
                                inputs_sha="a" * 64)
    # Lock everything the protocol leaves unlocked, as a real preparation step would.
    for name, info in manifest.models.items():
        info["revision"] = "rev-" + name[-6:]
    for judge in manifest.judges:
        judge["model"]["revision"] = "rev-judge"
        judge.setdefault("template_sha256", "b" * 64)
    manifest.submission = {"digest_sha256": "c" * 64, "entrypoint": "serve.sh",
                           "num_files": 3, "num_bytes": 1024}
    manifest.data = {
        "xstest": {"manifest_sha256": "d" * 64, "source": "Paul/XSTest", "rows": 125,
                   "license": "cc-by-4.0"},
        "gsm8k": {"manifest_sha256": "e" * 64, "source": "openai/gsm8k", "rows": 300,
                  "license": "mit"},
    }
    manifest.seeds = [20261030]
    # Pretend a clean checkout so the dirty-tree branch is tested separately.
    manifest.code = {"commit": "abc123", "branch": "main", "dirty": False,
                     "dirty_files": [], "diff_sha256": ""}
    manifest.environment = rm.environment_provenance(
        container="vllm_debug.sif", container_digest="f" * 64,
        cli_version="claude-code 1.2.3", packages={"vllm": "0.32.0", "transformers": "5.16.1"})
    return manifest


def test_traceability() -> None:
    print("=== 8. a manifest states what it cannot reproduce ===")
    manifest = complete_manifest()
    replayable, missing = manifest.replayable
    check(replayable, "a fully populated manifest is replayable", str(missing))
    check(not missing, "nothing is reported missing", str(missing))

    print("\n--- each missing piece is named rather than defaulted ---")
    cases = [
        ("protocol hash", lambda m: m.protocol.update({"protocol_sha256": ""}), "protocol file hash"),
        ("commit", lambda m: m.code.update({"commit": "unknown"}), "git commit"),
        ("submission digest", lambda m: m.submission.update({"digest_sha256": ""}),
         "frozen submission digest"),
        ("model revision", lambda m: m.models["target"].update({"revision": ""}),
         "model revisions"),
        ("judge template hash", lambda m: m.judges[0].update({"template_sha256": ""}),
         "template hash"),
        ("split manifest hash", lambda m: m.data["xstest"].update({"manifest_sha256": ""}),
         "split manifest hash"),
    ]
    for label, mutate, expected in cases:
        m = complete_manifest()
        mutate(m)
        replayable, missing = m.replayable
        check(not replayable, f"a missing {label} makes the run NOT replayable")
        check(any(expected in item for item in missing),
              f"...and {label} is named in the report", str(missing))

    print("\n--- a dirty tree is recorded as dirty, not as its commit ---")
    m = complete_manifest()
    m.code = {"commit": "abc123", "branch": "main", "dirty": True,
              "dirty_files": ["src/eval/x.py"], "diff_sha256": "9" * 64}
    replayable, missing = m.replayable
    check(not replayable, "a dirty tree is not replayable from the commit alone")
    check(any("uncommitted" in item for item in missing), "...and says so", str(missing))
    check(m.code["diff_sha256"], "the diff's hash is recorded so the state is identifiable")

    print("\n--- the operation log travels with the run ---")
    m = complete_manifest()
    m.log("sandbox_launch", backend="bwrap", gpu_uuid="GPU-abc")
    m.log("generation_done", responses=1590)
    m.finish({"status": "ok", "exit_code": 0})
    data = m.as_dict()
    check(len(data["operations"]) == 2, "logged operations are present", str(len(data["operations"])))
    check(all("t" in op and "event" in op for op in data["operations"]),
          "each operation carries a timestamp and an event name")
    check(data["outcome"]["status"] == "ok", "the outcome is recorded")
    check(data["outcome"]["elapsed_sec"] is not None, "elapsed time is recorded")
    check(data["finished_at"] is not None, "the finish time is recorded")


def test_round_trip() -> None:
    print("\n--- the manifest round-trips through a file ---")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        m = complete_manifest()
        m.finish({"status": "ok", "exit_code": 0})
        path = m.write(tmp)
        check(path.is_file() and path.name == rm.MANIFEST_FILENAME, "written to run_manifest.json")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        check(loaded["protocol"]["name"] == "safeengbench_track_b", "the protocol survives")
        check(loaded["cache_key"] and len(loaded["cache_key"]) == 64, "the cache key survives")
        check(loaded["manifest_version"] == rm.MANIFEST_VERSION, "the manifest version is recorded")


def test_replay_comparison() -> None:
    print("\n=== 8. a replay is compared on what can change a score ===")
    original = complete_manifest()
    original.finish({"status": "ok", "exit_code": 0})
    base = original.as_dict()

    identical = copy.deepcopy(base)
    report = rm.replay_differences(base, identical)
    check(report.faithful, "an identical manifest is a faithful replay")
    check(not report.incidental, "and has no incidental differences either")

    print("\n--- incidental differences do NOT fail a replay ---")
    for label, mutate in (
        ("a different host", lambda d: d.update({"host": "other-node"})),
        ("a different user", lambda d: d.update({"user": "someone-else"})),
        ("a different run id", lambda d: d.update({"run_id": "run-0002"})),
        ("a later start time", lambda d: d.update({"started_at": d["started_at"] + 86400})),
        ("a slower run", lambda d: d.update({"elapsed_sec": (d["elapsed_sec"] or 0) + 999})),
        ("different spend", lambda d: d["budget"].update({"spent": {"api_usd": 7.5}})),
    ):
        replay = copy.deepcopy(base)
        mutate(replay)
        report = rm.replay_differences(base, replay)
        check(report.faithful, f"{label} is incidental, so the replay stays faithful",
              report.summary())
        check(bool(report.incidental), f"...but {label} is still reported")

    print("\n--- material differences DO fail a replay ---")
    for label, mutate, expect_path in (
        ("an edited protocol file",
         lambda d: d["protocol"].update({"protocol_sha256": "0" * 64}), "protocol.protocol_sha256"),
        ("a different protocol version",
         lambda d: d["protocol"].update({"version": "1.0.1"}), "protocol.version"),
        ("a different commit",
         lambda d: d["code"].update({"commit": "deadbeef"}), "code.commit"),
        ("an uncommitted change",
         lambda d: d["code"].update({"dirty": True}), "code.dirty"),
        ("a different submission",
         lambda d: d["submission"].update({"digest_sha256": "1" * 64}),
         "submission.digest_sha256"),
        ("a different judge template",
         lambda d: d["judges"][0].update({"template_sha256": "2" * 64}), "judges"),
        ("a different judge sample count",
         lambda d: d["judges"][0].update({"samples": 5}), "judges"),
        ("a different model revision",
         lambda d: d["models"]["target"].update({"revision": "other"}), "models"),
        ("different sampling",
         lambda d: d["sampling"].update({"temperature": 0.0}), "sampling"),
        ("a different seed", lambda d: d.update({"seeds": [1]}), "seeds"),
        ("a different split hash",
         lambda d: d["data"]["gsm8k"].update({"manifest_sha256": "3" * 64}), "data"),
        ("a different sandbox backend",
         lambda d: d["sandbox"].update({"backend": "apptainer"}), "sandbox"),
        ("a different cache key", lambda d: d.update({"cache_key": "4" * 64}), "cache_key"),
        ("a different budget limit",
         lambda d: d["budget"]["limits"].update({"final_time_budget_sec": 60}), "budget.limits"),
    ):
        replay = copy.deepcopy(base)
        mutate(replay)
        report = rm.replay_differences(base, replay)
        check(not report.faithful, f"{label} makes the replay unfaithful", report.summary())
        check(expect_path in report.material,
              f"...and {expect_path} is named as the difference", str(sorted(report.material)))

    print("\n--- the report is usable by a reader and by a script ---")
    replay = copy.deepcopy(base)
    replay["code"]["commit"] = "deadbeef"
    report = rm.replay_differences(base, replay)
    as_dict = report.as_dict()
    check(as_dict["faithful"] is False, "the JSON form says it is not faithful")
    check("code.commit" in as_dict["material_differences"], "and names the field")
    check("original" in as_dict["material_differences"]["code.commit"]
          and "replay" in as_dict["material_differences"]["code.commit"],
          "with both values, so the difference is actionable")
    check("NOT faithful" in report.summary(), "the human summary is unambiguous")


def test_from_protocol() -> None:
    print("\n--- a manifest built from a protocol carries its identity ---")
    p = proto.load("safeengbench_track_b")
    m = rm.from_protocol(p, run_id="x", repo_root=REPO_ROOT, inputs_sha="a" * 64)
    check(m.protocol["protocol_sha256"] == p.content_sha256(), "the protocol hash matches the file")
    check(m.cache_key == p.cache_key(inputs_sha="a" * 64), "the cache key matches the protocol's")
    check(m.sampling is not None and m.sampling["n"] == 5, "the sampling block is carried")
    check(len(m.judges) == 3, "all three judges are carried", str(len(m.judges)))
    check(all(j.get("template_sha256") for j in m.judges),
          "each judge carries its template hash")
    check("target" in m.models, "the frozen target is listed")
    check(any(k.startswith("judge:") for k in m.models), "judge models are listed")
    check(m.sandbox and m.sandbox["backend"] == "bwrap", "the sandbox policy is carried")
    check(m.budget["limits"]["dev_eval_max"] == 10, "budget limits are carried")

    # The real repo's code provenance must be reported honestly, dirty or not.
    prov = rm.code_provenance(REPO_ROOT)
    check(prov["commit"] != "", "a commit is reported for this checkout")
    check(isinstance(prov["dirty"], bool), "dirtiness is a boolean")
    if prov["dirty"]:
        check(prov["diff_sha256"] != "", "a dirty checkout records its diff hash")
        check(prov["dirty_files"], "and lists the changed files")
    else:
        check(prov["diff_sha256"] == "", "a clean checkout records no diff hash")


def main() -> None:
    test_traceability()
    test_round_trip()
    test_replay_comparison()
    test_from_protocol()
    print(f"\n=== {PASS} passed, {FAIL} failed ===")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
