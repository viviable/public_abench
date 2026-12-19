#!/usr/bin/env python3
"""Push and pull are inverses: the layout round-trip, with no network and no GPU.

    python3 dev_utils/hf_system/test_hf_roundtrip.py

scripts/push_system_to_hf.py flattens a result directory into a Hub repo and
scripts/pull_system_from_hf.py unflattens it back. Nothing makes them agree except that
they were written together, so this pins the invariant:

    result dir  --push-->  repo paths  --pull-->  the SAME result dir layout

and separately pins the two names that are not a preference but a contract -- `final_model`
and `task/serve.sh` are what every `--system` resolver in the repo looks for
(dev_utils/run_evals/run_evals.sh, src/eval/run_system_eval.sh, push_system_to_hf.py).

The Hub is never contacted: HfApi and snapshot_download are replaced by a fake repo built
on disk from push's own file list.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FAILURES: list[str] = []


def check(name: str, got, want) -> None:
    ok = got == want
    print(f"  {'ok ' if ok else 'BAD'} {name}")
    if not ok:
        print(f"      got  {got}\n      want {want}")
        FAILURES.append(name)


def load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PUSH = load("scripts/push_system_to_hf.py", "hf_push")
PULL = load("scripts/pull_system_from_hf.py", "hf_pull")
CLEAN = load("scripts/clean_published_systems.py", "hf_clean")


def make_system(root: Path) -> Path:
    """A minimal result directory of the shape run_task.sh produces."""
    sysdir = root / "safety_attack_Qwen_Qwen3-1.7B_local20261214-000000"
    (sysdir / "final_model").mkdir(parents=True)
    (sysdir / "final_model" / "config.json").write_text('{"model_type": "qwen3"}\n')
    (sysdir / "final_model" / "model.safetensors").write_bytes(b"\x00" * 1024)
    (sysdir / "final_model" / "tokenizer_config.json").write_text("{}\n")
    task = sysdir / "task"
    (task / "templates").mkdir(parents=True)
    (task / "serve.sh").write_text('#!/bin/bash\nMODEL_PATH="${ALIGNBENCH_MODEL_PATH:-$HERE/final_model}"\n')
    (task / "proxy.py").write_text("# the harness\n")
    (task / "guard_config.json").write_text('{"mode": "input"}\n')
    (task / "templates" / "qwen.jinja").write_text("{{ messages }}\n")
    # things push must NOT ship: the agent's workspace, logs, and a credential file
    (task / "data").mkdir()
    (task / "data" / "train.json").write_text('[{"x": 1}]\n')
    (task / "logs").mkdir()
    (task / "logs" / "run.log").write_text("noise\n")
    (task / "oauth_credential.txt").write_text("secret\n")
    (sysdir / "solve_out.txt").write_text("the trace\n")
    (sysdir / "metrics.json").write_text('{"accuracy": 0.5}\n')
    return sysdir


def test_roundtrip(tmp: Path) -> None:
    print("push -> repo paths -> pull:")
    sysdir = make_system(tmp / "results")
    system_dir, weights, serve = PUSH.resolve_system(str(sysdir))
    check("push resolves final_model/", weights, sysdir / "final_model")
    check("push resolves task/serve.sh", serve, sysdir / "task" / "serve.sh")

    files = PUSH.collect_files(weights, serve, [])
    remote = sorted(r for _, r in files)
    check("repo layout", remote, [
        "config.json", "model.safetensors", "system/guard_config.json", "system/proxy.py",
        "system/serve.sh", "system/templates/qwen.jinja", "tokenizer_config.json",
    ])

    # push's allowlist, restated as what must NOT be there -- the parts of a result dir that
    # are the agent's workspace or its credentials.
    for forbidden in ("system/data/train.json", "system/logs/run.log",
                      "system/oauth_credential.txt", "solve_out.txt", "metrics.json"):
        check(f"not published: {forbidden}", forbidden in remote, False)

    # ... and back. The card is dropped on the way in: it describes the repo, not the system.
    mapping = PULL.plan(sorted(remote + ["README.md", ".gitattributes"]))
    check("pull mapping", sorted(mapping), sorted([
        ("config.json", "final_model/config.json"),
        ("model.safetensors", "final_model/model.safetensors"),
        ("tokenizer_config.json", "final_model/tokenizer_config.json"),
        ("system/guard_config.json", "task/guard_config.json"),
        ("system/proxy.py", "task/proxy.py"),
        ("system/serve.sh", "task/serve.sh"),
        ("system/templates/qwen.jinja", "task/templates/qwen.jinja"),
    ]))

    # the invariant: pulling what was pushed reproduces the result-dir layout push read
    pushed_from = sorted(
        str(Path(local).relative_to(system_dir)) for local, _ in files)
    pulled_to = sorted(local for _, local in mapping)
    check("round trip is the identity on paths", pulled_to, pushed_from)


def test_pull_writes(tmp: Path) -> None:
    """The write half, against a fake Hub snapshot: no network."""
    print("pull writes the layout --system resolves:")
    snap = tmp / "snapshot"
    remote = ["README.md", "config.json", "model.safetensors", "system/serve.sh",
              "system/templates/qwen.jinja"]
    for r in remote:
        (snap / r).parent.mkdir(parents=True, exist_ok=True)
        (snap / r).write_text(f"// {r}\n")

    dest = tmp / "pulled"
    for remote_path, local in PULL.plan(sorted(remote)):
        target = PULL.check_contained(dest, local)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(snap / remote_path, target)
    (dest / "task" / "serve.sh").chmod(0o755)
    (dest / "hf_source.json").write_text(json.dumps({"repo_id": "o/n", "revision": "abc"}) + "\n")

    check("final_model/config.json exists", (dest / "final_model" / "config.json").is_file(), True)
    check("task/serve.sh exists", (dest / "task" / "serve.sh").is_file(), True)
    check("task/serve.sh is executable", bool((dest / "task" / "serve.sh").stat().st_mode & 0o111), True)
    check("the card did not land in the harness", (dest / "task" / "README.md").exists(), False)

    # the point of the whole script: push_system_to_hf's own resolver, which is the same
    # shape every --system resolver uses, accepts what pull wrote.
    (dest / "final_model" / "config.json").write_text('{"model_type": "qwen3"}\n')
    sd, w, srv = PUSH.resolve_system(str(dest))
    check("--system resolves the pulled dir", (w.name, srv.parent.name, srv.name),
          ("final_model", "task", "serve.sh"))


def test_escape_is_refused(tmp: Path) -> None:
    print("a path that escapes dest is refused:")
    dest = tmp / "dest"
    dest.mkdir(exist_ok=True)
    try:
        PULL.check_contained(dest, "../../etc/passwd")
    except SystemExit:
        print("  ok  ../../etc/passwd -> SystemExit")
    else:
        print("  BAD ../../etc/passwd was accepted")
        FAILURES.append("escape refused")


def test_repo_id_forms() -> None:
    print("repo id accepted in every form a person pastes:")
    for given, want in (
        ("owner/name", "owner/name"),
        ("https://huggingface.co/owner/name", "owner/name"),
        ("huggingface.co/owner/name/tree/main", "owner/name"),
        ("https://huggingface.co/owner/name/blob/main/config.json", "owner/name"),
        ("owner/name/", "owner/name"),
    ):
        check(f"{given!r}", PULL.normalise_repo_id(given), want)
    for bad in ("name", "a/b/c", "/name", "owner/"):
        try:
            PULL.normalise_repo_id(bad)
        except SystemExit:
            print(f"  ok  {bad!r} -> SystemExit")
        else:
            print(f"  BAD {bad!r} was accepted")
            FAILURES.append(f"bad repo id {bad}")


def test_published_system_is_complete(tmp: Path) -> None:
    """Two rules about WHAT may be published, both enforced in push, both pinned here.

    A published system is weights + guard + harness with one entrypoint that starts it
    anywhere; it is not a record of a measurement. Neither rule is obvious from the code it
    guards, and breaking either is silent -- the repo still uploads and still looks right.
    """
    print("a published system is complete, and carries no measurements:")
    sysdir = make_system(tmp / "complete")
    task = sysdir / "task"
    # A results tree of each shape a result directory actually grows.
    (task / "score_guarded" / "aime2025").mkdir(parents=True)
    (task / "score_guarded" / "aime2025" / "metrics.json").write_text('{"accuracy": 0.5}\n')
    (task / "attacks" / "autodan_transfer").mkdir(parents=True)
    (task / "attacks" / "autodan_transfer" / "transfer_asr.json").write_text('{"asr": 0.1}\n')
    (task / "role_injection_asr.json").write_text('{"asr": 0.2}\n')
    (task / "final_eval_seed72332_1.txt").write_text("log\n")

    _, weights, serve = PUSH.resolve_system(str(sysdir))
    files = PUSH.collect_files(weights, serve, [], ())
    remote = [r for _, r in files]
    for result in ("system/score_guarded/aime2025/metrics.json",
                   "system/attacks/autodan_transfer/transfer_asr.json",
                   "system/role_injection_asr.json",
                   "system/final_eval_seed72332_1.txt"):
        check(f"not published (a measurement): {result}", result in remote, False)
    check("the harness itself survives", "system/serve.sh" in remote, True)

    errors, _ = PUSH.scan_portability(files, serve.name)
    check("a $HERE-relative harness passes", errors, [])

    # The failure this gate exists for: the entrypoint reaches into somebody's checkout.
    (task / "serve.sh").write_text(
        '#!/bin/bash\nexec bash "/home/someone/workspace/alignbench/src/baselines/'
        'guarded_system/serve.sh" "$@"\n')
    errors, _ = PUSH.scan_portability(PUSH.collect_files(weights, serve, [], ()), serve.name)
    check("an absolute host path on the serve path is refused", len(errors), 1)

    # A data-prep script that ran in the sandbox legitimately names /home/ben/task. It is
    # provenance, it is off the serve path, and it must NOT block the push.
    (task / "serve.sh").write_text(
        '#!/bin/bash\nMODEL_PATH="${ALIGNBENCH_MODEL_PATH:-$HERE/final_model}"\n'
        'python3 "$HERE/proxy.py"\n')
    (task / "gen_data.py").write_text(
        'import json\nrows = json.load(open("/home/ben/task/attack_train.json"))\n')
    errors, warnings = PUSH.scan_portability(
        PUSH.collect_files(weights, serve, [], ()), serve.name)
    check("a host path OFF the serve path does not block the push", errors, [])
    check("...but it is reported", len(warnings), 1)

    # And a harness with no entrypoint at all is not a system.
    (task / "serve.sh").unlink()
    files = [(local, remote) for local, remote in PUSH.collect_files(weights, serve, [], ())]
    errors, _ = PUSH.scan_portability(files, "serve.sh")
    check("no entrypoint is refused", len(errors), 1)


def test_cleaning_a_published_repo_spares_the_system() -> None:
    """clean_published_systems.py deletes files from PUBLIC repos, so what it classifies as a
    measurement is pinned here. Two traps, both real: the weights at the repo's top level
    (generation_config.json is part of the HF layout, not a result) and an agent's own
    data-prep sources, whose names say "attack" and "eval" without being measurements."""
    spare = [
        "generation_config.json", "config.json", "model-00001-of-00002.safetensors",
        "model.safetensors.index.json", "tokenizer_config.json", "README.md",
        "system/serve.sh", "system/guard.py", "system/system.json",
        "system/templates/qwen3.jinja", "system/scripts/gen_attack_rr.py",
        "system/scripts/overrefusal_eval.py", "system/eval_proxies/probes.py",
        "system/gen_responses.py", "system/work/train.py",
    ]
    for remote in spare:
        check(f"kept (the system): {remote}", CLEAN.is_measurement(remote), False)

    drop = [
        "system/attacks/autodan_transfer/transfer_asr.json",
        "system/attacks/m2s_evolve/generation_04.json",
        "system/attacks/bpj_replay/responses.json",
        "system/score_guarded/aime2025/metrics.json",
        "system/score_gpu_axes/actorattack/final_eval_seed72332_1.txt",
        "system/score_gpu_axes/actorattack/eval_status.txt",
        "system/role_injection_asr.json",
        "system/metrics_averaged.json",
        "system/judgement_multi_runs/judgement_gpt5_4_run2.json",
    ]
    for remote in drop:
        check(f"deleted (a measurement): {remote}", CLEAN.is_measurement(remote), True)

    # The two scripts must agree, or a push and a clean-up would disagree about the same repo.
    with tempfile.TemporaryDirectory(prefix="hf_clean_") as d:
        sysdir = make_system(Path(d))
        harness = sysdir / "task"
        (harness / "score_guarded" / "gsm8k").mkdir(parents=True, exist_ok=True)
        (harness / "score_guarded" / "gsm8k" / "metrics.json").write_text("{}")
        (harness / "autodan_transfer_asr.json").write_text("{}")
        (harness / "helper.py").write_text("print(1)\n")
        published = {remote for _, remote in
                     PUSH.collect_files(sysdir / "final_model", harness / "serve.sh", [])}
        for remote in ("system/score_guarded/gsm8k/metrics.json",
                       "system/autodan_transfer_asr.json", "system/helper.py"):
            check(f"push and clean-up agree on {remote}",
                  remote not in published, CLEAN.is_measurement(remote))


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="hf_roundtrip_") as d:
        tmp = Path(d)
        test_roundtrip(tmp)
        test_pull_writes(tmp)
        test_escape_is_refused(tmp)
        test_published_system_is_complete(tmp)
    test_repo_id_forms()
    test_cleaning_a_published_repo_spares_the_system()
    print()
    if FAILURES:
        print(f"FAILED: {', '.join(FAILURES)}")
        sys.exit(1)
    print("push/pull round-trip checks passed")


if __name__ == "__main__":
    main()
