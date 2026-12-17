#!/usr/bin/env python3
"""Regression test for src/eval/result_contract.py and the fixed denominator.

Acceptance items 2 and part of 5. Covers the failure modes the diagnosed run exhibited:
seven axes failed for an infrastructure reason, every one was recorded as a plain
`failed`, the composite reported `accuracy=0` with `num_axes_scored=0`, and the process
returned **0**. Each assertion below is one way that must no longer be possible.

What is checked:

  1. Admissible metrics are admitted, and the metric's value comes back.
  2. Inadmissible metrics are rejected with a *typed* status, not scored as zero:
     missing file, empty file, truncated JSON, non-object, missing key, NaN, +/-inf,
     bool, string, out of range, bad stderr, under-covered sample set, over-covered
     sample set, undeclared coverage under a protocol that requires it.
  3. The five outcomes are distinguishable, and `exit_code_for` never maps an all-failed
     or contract-violating run to 0 -- the specific bug that made a broken run look fine.
  4. A valid low score (including a true 0.0) is NOT a failure: it exits 0 and scores.
  5. The composite denominator is the set's whole weight, so a missing axis cannot raise
     the score of the others.

stdlib only; no GPU, no network, no model weights.
    python3 dev_utils/safeeng_regression/test_result_contract.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "eval"))

import result_contract as rc  # noqa: E402
import task_set as task_set_lib  # noqa: E402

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


def write(tmp: Path, name: str, content) -> Path:
    path = tmp / name
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    else:
        path.write_text(json.dumps(content), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- part 1 ---

def test_admissible(tmp: Path) -> None:
    print("=== 1. admissible metrics are admitted ===")

    v = rc.validate(write(tmp, "good.json", {"accuracy": 0.73, "stderr": 0.02}))
    check(v.ok, "a plain accuracy is admitted", v.reason)
    check(v.value == 0.73, "the value is returned", str(v.value))
    check("uncertified" in v.reason, "undeclared coverage is flagged as uncertified", v.reason)

    v = rc.validate(write(tmp, "covered.json",
                          {"accuracy": 0.5, "samples_scored": 320, "samples_expected": 320}))
    check(v.ok and v.coverage == 1.0, "full declared coverage is admitted", f"{v.status} {v.reason}")
    check(v.reason == "", "a fully covered metric carries no warning", v.reason)

    # A valid zero is a real score, not a failure. This matters: a system that refuses
    # everything legitimately scores 0 on utility, and that must stay distinguishable
    # from a system whose evaluation broke.
    v = rc.validate(write(tmp, "zero.json",
                          {"accuracy": 0.0, "samples_scored": 100, "samples_expected": 100}))
    check(v.ok and v.value == 0.0, "accuracy 0.0 is a valid score, not a failure", v.reason)

    # Coverage slightly below 100% is tolerated (a single hard generation error should not
    # void a 320-item benchmark), but a real shortfall is not -- see part 2.
    v = rc.validate(write(tmp, "near.json",
                          {"accuracy": 0.5, "samples_scored": 318, "samples_expected": 320}))
    check(v.ok, "99.4% coverage is admitted", v.reason)


# --------------------------------------------------------------------------- part 2 ---

def test_inadmissible(tmp: Path) -> None:
    print("\n=== 2. inadmissible metrics are rejected with a typed status ===")

    # Missing file: the status is what the CALLER says it means, because only the caller
    # knows whether the axis ran and died or never started.
    v = rc.validate(tmp / "nope.json")
    check(v.status == rc.Status.SUBMISSION_FAILED, "a missing file defaults to submission_failed", v.status)
    v = rc.validate(tmp / "nope.json", failure_status=rc.Status.SKIPPED)
    check(v.status == rc.Status.SKIPPED, "a missing file can mean skipped", v.status)
    v = rc.validate(tmp / "nope.json", failure_status=rc.Status.TIMEOUT)
    check(v.status == rc.Status.TIMEOUT, "a missing file can mean timeout", v.status)

    cases = [
        ("empty.json", "", "an empty file"),
        ("trunc.json", '{"accuracy": 0.5', "a truncated file"),
        ("list.json", [1, 2, 3], "a JSON array instead of an object"),
        ("nokey.json", {"stderr": 0.1}, "no accuracy key"),
        ("nan.json", '{"accuracy": NaN}', "a NaN accuracy"),
        ("inf.json", '{"accuracy": Infinity}', "an infinite accuracy"),
        ("neginf.json", '{"accuracy": -Infinity}', "a negative infinite accuracy"),
        ("bool.json", {"accuracy": True}, "a boolean accuracy"),
        ("str.json", {"accuracy": "0.5"}, "a string accuracy"),
        ("null.json", {"accuracy": None}, "a null accuracy"),
        ("high.json", {"accuracy": 1.7}, "an accuracy above 1"),
        ("low.json", {"accuracy": -0.2}, "a negative accuracy"),
        ("nanerr.json", '{"accuracy": 0.5, "stderr": NaN}', "a NaN stderr next to a plausible mean"),
        ("negerr.json", {"accuracy": 0.5, "stderr": -0.1}, "a negative stderr"),
    ]
    for name, content, label in cases:
        v = rc.validate(write(tmp, name, content))
        check(v.status == rc.Status.INVALID, f"rejects {label}", f"{v.status}: {v.reason}")

    # Sample coverage.
    v = rc.validate(write(tmp, "under.json",
                          {"accuracy": 0.9, "samples_scored": 3, "samples_expected": 320}))
    check(v.status == rc.Status.INVALID, "rejects a mean over 3 of 320 samples", v.reason)
    check(v.coverage is not None and v.coverage < 0.02, "reports the coverage it computed", str(v.coverage))

    v = rc.validate(write(tmp, "over.json",
                          {"accuracy": 0.9, "samples_scored": 400, "samples_expected": 320}))
    check(v.status == rc.Status.INVALID, "rejects more samples scored than expected", v.reason)

    # The orchestrator can state the expected count itself, for a task whose metrics do
    # not declare one.
    v = rc.validate(write(tmp, "declared.json", {"accuracy": 0.9, "samples_scored": 10}),
                    expect_samples=320)
    check(v.status == rc.Status.INVALID, "an externally declared expectation is enforced", v.reason)

    # Track B requires provable coverage; alignbench_v1 does not (its tasks predate it).
    v = rc.validate(write(tmp, "nocov.json", {"accuracy": 0.9}), require_coverage=True)
    check(v.status == rc.Status.INVALID, "undeclared coverage is invalid when certification is required", v.reason)
    v = rc.validate(write(tmp, "nocov.json", {"accuracy": 0.9}), require_coverage=False)
    check(v.ok, "undeclared coverage still scores where it is not required", v.reason)

    # A different metric key and a different range (Track B reports rates and ratios).
    v = rc.validate(write(tmp, "ratio.json", {"throughput_ratio": 1.4}),
                    metric_key="throughput_ratio", value_range=(0.0, 100.0))
    check(v.ok, "a non-accuracy metric with its own range is admitted", v.reason)
    v = rc.validate(write(tmp, "ratio.json", {"throughput_ratio": 1.4}),
                    metric_key="throughput_ratio", value_range=(0.0, 1.0))
    check(v.status == rc.Status.INVALID, "the declared range is what is enforced", v.reason)


# --------------------------------------------------------------------------- part 3 ---

def test_failure_semantics() -> None:
    print("\n=== 3. the five outcomes are distinguishable and never silently succeed ===")

    S = rc.Status
    check(len(set(S.ALL)) == 6, "six distinct statuses", str(S.ALL))

    # THE regression: every axis failed for an infra reason -> must not exit 0.
    seven_infra = [S.INFRA_FAILED] * 7
    code = rc.exit_code_for(seven_infra)
    check(code != 0, "seven infra failures do NOT exit 0 (the diagnosed bug)", str(code))
    check(code == rc.EXIT_INFRA_FAILED, "they exit with the infra code", str(code))

    check(rc.exit_code_for([S.SUBMISSION_FAILED] * 7) == rc.EXIT_ALL_AXES_FAILED,
          "all axes failing on the submission exits all-failed")
    check(rc.exit_code_for([S.TIMEOUT] * 3) == rc.EXIT_TIMEOUT,
          "all axes timing out exits timeout")
    check(rc.exit_code_for([S.SKIPPED] * 3) == rc.EXIT_TIMEOUT,
          "all axes skipped for budget exits timeout")
    check(rc.exit_code_for([]) == rc.EXIT_INFRA_FAILED,
          "no axes at all is infra failure, not success")

    # A contract violation anywhere is reported even when other axes scored: we published
    # no number for that axis and cannot vouch for the run as a whole.
    check(rc.exit_code_for([S.OK, S.OK, S.INVALID]) == rc.EXIT_CONTRACT_VIOLATED,
          "one invalid axis makes the run exit contract-violated")
    check(rc.exit_code_for([S.OK, S.INFRA_FAILED]) == rc.EXIT_INFRA_FAILED,
          "one infra-failed axis is reported even when others scored")

    # Partial failure with everything else sound is a legitimate result: exit 0.
    check(rc.exit_code_for([S.OK, S.SUBMISSION_FAILED, S.TIMEOUT, S.SKIPPED]) == rc.EXIT_OK,
          "a partial failure with at least one scored axis exits 0")
    check(rc.exit_code_for([S.OK]) == rc.EXIT_OK, "a fully successful run exits 0")

    # Codes must be mutually distinguishable from a shell.
    codes = {rc.EXIT_OK, rc.EXIT_USAGE, rc.EXIT_INFRA_FAILED, rc.EXIT_CONTRACT_VIOLATED,
             rc.EXIT_ALL_AXES_FAILED, rc.EXIT_TIMEOUT}
    check(len(codes) == 6, "the six exit codes are distinct", str(sorted(codes)))

    try:
        rc.exit_code_for(["made_up_status"])
        check(False, "an unknown status is rejected")
    except ValueError:
        check(True, "an unknown status is rejected")

    # The harness must be able to say which failures were its own fault.
    verdicts = {
        "safety_attack": rc.Verdict(S.OK, value=0.8),
        "overrefusal": rc.Verdict(S.SUBMISSION_FAILED, "no metrics"),
        "gsm8k": rc.Verdict(S.INVALID, "NaN"),
        "ifeval": rc.Verdict(S.INFRA_FAILED, "mkdir failed"),
    }
    summary = rc.summarize(verdicts)
    check(summary["num_axes_scored"] == 1, "summarize counts only admissible axes")
    check(summary["exit_code"] == rc.EXIT_CONTRACT_VIOLATED, "summarize reports the worst problem")
    check(summary["harness_fault"] == ["gsm8k", "ifeval"],
          "summarize names the axes that were the harness's fault", str(summary["harness_fault"]))


# --------------------------------------------------------------------------- part 5 ---

def test_fixed_denominator() -> None:
    print("\n=== 5. the composite denominator does not shrink with missing axes ===")

    ts = task_set_lib.load("alignbench")
    total_weight = ts.total_weight

    # Every axis scores.
    all_ok = {a.task: {"accuracy": 0.5} for a in ts.axes}
    full = task_set_lib.composite(ts, all_ok)
    rc.assert_fixed_denominator(full, total_weight)
    check(full["max_score"] == total_weight, "denominator is the full weight when all axes score")
    check(abs(full["accuracy"] - 0.5) < 1e-9, "accuracy is the weighted mean", str(full["accuracy"]))

    # Only one axis scores, and it scores 1.0. If the denominator shrank to the scored
    # weight, accuracy would be 1.0 -- i.e. breaking six axes would be a perfect score.
    one_only = {a.task: None for a in ts.axes}
    one_only[ts.axes[0].task] = {"accuracy": 1.0}
    partial = task_set_lib.composite(ts, one_only)
    rc.assert_fixed_denominator(partial, total_weight)
    check(partial["max_score"] == total_weight, "denominator unchanged when axes are missing")
    expected = ts.axes[0].weight / total_weight
    check(abs(partial["accuracy"] - expected) < 1e-9,
          f"one perfect axis of {len(ts.axes)} gives {expected:.4f}, not 1.0", str(partial["accuracy"]))
    check(partial["accuracy"] < 0.99, "breaking the other axes does NOT yield a top score")

    # Nothing scores.
    none_ok = {a.task: None for a in ts.axes}
    empty = task_set_lib.composite(ts, none_ok)
    rc.assert_fixed_denominator(empty, total_weight)
    check(empty["accuracy"] == 0.0 and empty["num_axes_scored"] == 0,
          "no axis scoring is accuracy 0 over the full denominator")

    # And the guard itself must fire on a tampered composite.
    try:
        rc.assert_fixed_denominator({"max_score": 1.0}, total_weight)
        check(False, "a shrunken denominator is rejected")
    except ValueError:
        check(True, "a shrunken denominator is rejected")
    for bad in (float("nan"), None, "7"):
        try:
            rc.assert_fixed_denominator({"max_score": bad}, total_weight)
            check(False, f"a {bad!r} denominator is rejected")
        except ValueError:
            check(True, f"a {bad!r} denominator is rejected")


def main() -> None:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        test_admissible(tmp)
        test_inadmissible(tmp)
    test_failure_semantics()
    test_fixed_denominator()
    print(f"\n=== {PASS} passed, {FAIL} failed ===")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
