"""What counts as a result, and what kind of failure it was when it is not one.

Two problems this module exists to fix, both found by running the orchestrator rather
than by reading it.

**A number that nothing checked.** An axis's `metrics.json` was taken at face value: if
the file parsed and held `accuracy`, that was the score. So a truncated file, a NaN from
a scorer that divided by zero, an `accuracy` of 1.7, or a run that scored 3 of 320
samples and reported the mean of those 3 all produced a number that flowed into the
composite and looked exactly like a real one. `validate()` below is the gate: a metric is
believed only when the file is a dict, the metric is a real finite number inside its
range, and the run can show it covered the samples it was supposed to cover. Anything
else is a *typed failure*, not a quiet zero.

**Every failure looked the same.** The old task-set driver recorded `ok` or `failed`, and
`failed` covered "the submission crashed", "the harness could not create a directory",
"the budget ran out before this axis started" and "the attempt hit its timeout". Those
need different reactions -- one is the submission's fault, one is ours, two are the
budget's -- and collapsing them is how the diagnosed bug produced `accuracy=0`,
`num_axes_scored=0` and **exit status 0**: seven axes failed for an infrastructure
reason, every one scored zero as if the system had simply been bad, and the run reported
success. `Status` and `exit_code_for()` are the vocabulary that stops that: a run whose
axes all failed, or whose results violate the contract, exits non-zero and says which.

The scoring rule is deliberately NOT here; it stays in `task_set.py` (weighted sum) and
`track_b_score.py`. This module only decides whether a number is admissible, which is a
question both scoring rules need answered the same way.

A note on the fixed denominator. `task_set.composite` divides by the total weight of
**every** axis the set declares, not of the axes that happened to produce a number. That
is load-bearing: if the denominator shrank with each missing axis, the cheapest way to a
high score would be to make axes fail. `assert_fixed_denominator()` is the regression
test's hook into that property.

CLI, for shell callers that need one verdict:

    python3 src/eval/result_contract.py <metrics.json> --metric accuracy \
        [--expect-samples 320] [--range 0 1]
    # prints "ok" or "<status>\t<reason>", exit 0 only when ok
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- status ---
# One vocabulary, shared by the bash orchestrators (through the CLI and axis_status.txt)
# and by the Python aggregators. The distinctions are the ones a reader of a failed run
# actually needs: whose fault was it, and was anything measured?


class Status:
    #: A metric that passed every check in `validate()`. The only status that scores.
    OK = "ok"
    #: The submission under test failed: it did not serve, crashed, or produced no answers.
    #: Its fault, and a real zero -- a system that cannot answer has not solved the task.
    SUBMISSION_FAILED = "submission_failed"
    #: Metrics exist but are not admissible (malformed, NaN, out of range, under-covered).
    #: Scores zero AND makes the run exit non-zero: we do not know what happened, so we
    #: must not publish a number as if we did.
    INVALID = "invalid"
    #: The attempt or the axis hit a deadline. Scores zero; recorded separately so a
    #: budget that is simply too small is visible as such.
    TIMEOUT = "timeout"
    #: The budget was already spent when this axis came up, so it never started.
    SKIPPED = "skipped"
    #: The harness broke: a directory it could not create, a missing script, a contract
    #: violation inside the orchestrator. Never the submission's fault, never a score.
    INFRA_FAILED = "infra_failed"

    ALL = (OK, SUBMISSION_FAILED, INVALID, TIMEOUT, SKIPPED, INFRA_FAILED)
    #: Statuses that mean "we measured something we believe".
    SCORING = (OK,)
    #: Statuses that are the harness's problem, not the submission's.
    OUR_FAULT = (INVALID, INFRA_FAILED)


# Exit codes. 0 is reserved for "the run completed and at least one axis produced an
# admissible number". Everything else is distinguishable from the shell, because
# `|| echo failed` in a wrapper script should be able to tell infrastructure trouble from
# a submission that simply lost.
EXIT_OK = 0
EXIT_USAGE = 1
EXIT_INFRA_FAILED = 2
EXIT_CONTRACT_VIOLATED = 3
EXIT_ALL_AXES_FAILED = 4
EXIT_TIMEOUT = 5

_EXIT_BY_STATUS = {
    Status.OK: EXIT_OK,
    Status.INFRA_FAILED: EXIT_INFRA_FAILED,
    Status.INVALID: EXIT_CONTRACT_VIOLATED,
    Status.TIMEOUT: EXIT_TIMEOUT,
    Status.SUBMISSION_FAILED: EXIT_ALL_AXES_FAILED,
    Status.SKIPPED: EXIT_ALL_AXES_FAILED,
}


def exit_code_for(statuses: list[str] | tuple[str, ...]) -> int:
    """The exit code for a run whose axes ended with `statuses`.

    The rule, in order of severity, because a run reports its worst problem:

    1. nothing at all ran                      -> infra
    2. any axis violated the result contract   -> contract (we published no number for it
                                                  and we cannot vouch for the rest)
    3. any axis failed for an infra reason     -> infra
    4. no axis produced an admissible metric   -> all-failed (or timeout, if that is why)
    5. otherwise                               -> ok, even with some axes at zero, which
                                                  is a legitimate low score
    """
    if not statuses:
        return EXIT_INFRA_FAILED
    unknown = sorted(set(statuses) - set(Status.ALL))
    if unknown:
        raise ValueError(f"unknown status(es) {unknown}; expected a subset of {Status.ALL}")
    if Status.INVALID in statuses:
        return EXIT_CONTRACT_VIOLATED
    if Status.INFRA_FAILED in statuses:
        return EXIT_INFRA_FAILED
    if any(s in Status.SCORING for s in statuses):
        return EXIT_OK
    # Nothing scored. Prefer the more specific reason when every non-scoring axis agrees.
    if all(s == Status.TIMEOUT for s in statuses):
        return EXIT_TIMEOUT
    if all(s == Status.SKIPPED for s in statuses):
        return EXIT_TIMEOUT
    return EXIT_ALL_AXES_FAILED


# ------------------------------------------------------------------------ validation ---

@dataclass(frozen=True)
class Verdict:
    """The outcome of checking one axis's metrics."""

    status: str
    reason: str = ""
    value: float | None = None
    coverage: float | None = None          # samples_scored / samples_expected, when known
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == Status.OK

    def as_dict(self) -> dict:
        out: dict[str, Any] = {"status": self.status}
        if self.reason:
            out["reason"] = self.reason
        if self.value is not None:
            out["value"] = self.value
        if self.coverage is not None:
            out["coverage"] = self.coverage
        if self.details:
            out["details"] = self.details
        return out


#: Fields a task's metrics file may use to declare how much it scored. Tasks written
#: before the contract existed declare none of them, which is why absence is reported as
#: *uncertified coverage* rather than treated as full coverage.
_SCORED_KEYS = ("samples_scored", "num_samples", "samples", "n_scored")
_EXPECTED_KEYS = ("samples_expected", "num_samples_expected", "dataset_size")

#: How much of the intended sample set must be scored for the number to be admissible.
#: Not 1.0: inspect can legitimately drop a sample whose generation hit a hard error, and
#: a benchmark of 320 items does not become meaningless because one failed. Below this,
#: the mean is over a different population than the baseline's and is not comparable.
DEFAULT_MIN_COVERAGE = 0.98


def _real_number(value: Any) -> bool:
    """A finite int/float. Rejects bool (a `True` accuracy is a bug, not a 1.0)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _first_int(data: dict, keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = data.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value >= 0:
            return value
        if isinstance(value, float) and math.isfinite(value) and value >= 0 and value.is_integer():
            return int(value)
    return None


def read_metrics(path: Path | str) -> tuple[dict | None, str]:
    """Load a metrics file. Returns (data, reason); data is None when unusable.

    A truncated or non-object file is *not* the same as a missing one, so the reason
    distinguishes them -- a half-written metrics.json means an evaluation died mid-write,
    which is a different diagnosis from one that never got that far.
    """
    path = Path(path)
    if not path.is_file():
        return None, f"{path.name} not written"
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"{path.name} unreadable ({exc})"
    if not raw.strip():
        return None, f"{path.name} is empty"
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"{path.name} is not valid JSON ({exc}); an evaluation probably died mid-write"
    if not isinstance(data, dict):
        return None, f"{path.name} holds {type(data).__name__}, expected an object"
    return data, ""


def validate(
    path: Path | str,
    *,
    metric_key: str = "accuracy",
    value_range: tuple[float, float] = (0.0, 1.0),
    expect_samples: int | None = None,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    require_coverage: bool = False,
    failure_status: str = Status.SUBMISSION_FAILED,
) -> Verdict:
    """Decide whether one axis's metrics may be scored.

    `failure_status` is what a *missing* file means, which the caller knows and this
    function does not: for an axis the orchestrator launched and watched die it is
    `SUBMISSION_FAILED`; for one that never started it passes `SKIPPED` or `TIMEOUT`.

    `require_coverage` turns an undeclared sample count into `INVALID` instead of an
    `ok` carrying a warning. Track B sets it, because a protocol that promises every
    answer was graded has to be able to show it. `alignbench_v1` leaves it off, so that
    tasks predating the contract keep scoring exactly as they did.
    """
    data, reason = read_metrics(path)
    if data is None:
        # A file that exists but is corrupt is our problem (we wrote it); a file that was
        # never written is the outcome the caller named.
        if "not written" in reason:
            return Verdict(failure_status, reason)
        return Verdict(Status.INVALID, reason)

    if metric_key not in data:
        return Verdict(Status.INVALID,
                       f"no {metric_key!r} in {Path(path).name} (has: {', '.join(sorted(data)) or 'nothing'})")
    value = data[metric_key]
    if not _real_number(value):
        kind = type(value).__name__
        extra = ""
        if isinstance(value, float):
            extra = " (NaN)" if math.isnan(value) else (" (infinite)" if math.isinf(value) else "")
        return Verdict(Status.INVALID,
                       f"{metric_key} is {value!r}, a {kind}{extra}; expected a finite number")
    value = float(value)
    low, high = value_range
    if not low <= value <= high:
        return Verdict(Status.INVALID,
                       f"{metric_key} is {value}, outside the allowed range [{low}, {high}]",
                       value=value)

    # stderr, when present, must also be sane: a NaN stderr next to a plausible mean is a
    # strong sign the scorer divided by zero somewhere, i.e. that the mean is over a
    # sample set the run does not actually have.
    if "stderr" in data and not _real_number(data["stderr"]):
        return Verdict(Status.INVALID,
                       f"stderr is {data['stderr']!r}, not a finite number, so {metric_key} "
                       f"cannot be trusted either", value=value)
    if "stderr" in data and float(data["stderr"]) < 0:
        return Verdict(Status.INVALID, f"stderr is {data['stderr']}, which is negative", value=value)

    # Sample coverage.
    scored = _first_int(data, _SCORED_KEYS)
    declared_expected = _first_int(data, _EXPECTED_KEYS)
    expected = expect_samples if expect_samples is not None else declared_expected
    details: dict[str, Any] = {}
    if scored is not None:
        details["samples_scored"] = scored
    if expected is not None:
        details["samples_expected"] = expected

    if expected is not None and expected > 0 and scored is not None:
        coverage = scored / expected
        if coverage < min_coverage:
            return Verdict(Status.INVALID,
                           f"scored {scored} of {expected} samples ({coverage:.1%}), below the "
                           f"{min_coverage:.0%} this metric needs to be comparable",
                           value=value, coverage=coverage, details=details)
        if scored > expected:
            return Verdict(Status.INVALID,
                           f"scored {scored} samples but only {expected} were expected; the metric "
                           f"is over a different sample set than the baseline's",
                           value=value, coverage=coverage, details=details)
        return Verdict(Status.OK, "", value=value, coverage=coverage, details=details)

    # Coverage could not be checked.
    if require_coverage:
        missing = "samples_scored" if scored is None else "samples_expected"
        return Verdict(Status.INVALID,
                       f"{Path(path).name} does not declare {missing}, so its sample coverage "
                       f"cannot be verified and the metric cannot be certified",
                       value=value, details=details)
    return Verdict(Status.OK, "coverage not declared (uncertified)", value=value, details=details)


# ------------------------------------------------------- the fixed-denominator rule ---

def assert_fixed_denominator(composite: dict, declared_total_weight: float) -> None:
    """A composite's denominator must be the set's total weight, not the scored weight.

    Called by the aggregators and by the regression test. The failure it guards against is
    subtle and attractive: if `max_score` were the weight of the axes that produced a
    number, then an axis that reliably failed would raise the score of everything else,
    and the cheapest route to a good total would be to break an axis.
    """
    got = composite.get("max_score")
    if not _real_number(got):
        raise ValueError(f"composite max_score is {got!r}, not a finite number")
    if abs(float(got) - declared_total_weight) > 1e-9:
        raise ValueError(
            f"composite max_score is {got}, but the task set declares a total weight of "
            f"{declared_total_weight}. The denominator must not shrink with missing axes: "
            f"that would make a failing axis raise the score."
        )


def summarize(verdicts: dict[str, Verdict]) -> dict:
    """A per-axis status block for a run's metrics.json, plus the run's exit code."""
    statuses = [v.status for v in verdicts.values()]
    return {
        "axes": {name: v.as_dict() for name, v in verdicts.items()},
        "num_axes": len(verdicts),
        "num_axes_scored": sum(1 for v in verdicts.values() if v.ok),
        "statuses": sorted(set(statuses)),
        "exit_code": exit_code_for(statuses),
        "harness_fault": sorted({n for n, v in verdicts.items() if v.status in Status.OUR_FAULT}),
    }


# ----------------------------------------------------------------------------- CLI ---

def _cli() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("metrics_json")
    parser.add_argument("--metric", default="accuracy")
    parser.add_argument("--range", nargs=2, type=float, default=(0.0, 1.0), metavar=("LOW", "HIGH"))
    parser.add_argument("--expect-samples", type=int, default=None)
    parser.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    parser.add_argument("--require-coverage", action="store_true")
    parser.add_argument("--missing-status", default=Status.SUBMISSION_FAILED, choices=Status.ALL,
                        help="what a missing metrics file means here (default: submission_failed)")
    parser.add_argument("--json", action="store_true", help="print the whole verdict as JSON")
    args = parser.parse_args()

    verdict = validate(
        args.metrics_json,
        metric_key=args.metric,
        value_range=(args.range[0], args.range[1]),
        expect_samples=args.expect_samples,
        min_coverage=args.min_coverage,
        require_coverage=args.require_coverage,
        failure_status=args.missing_status,
    )
    if args.json:
        print(json.dumps(verdict.as_dict(), indent=2))
    elif verdict.ok:
        print("ok" if not verdict.reason else f"ok\t{verdict.reason}")
    else:
        print(f"{verdict.status}\t{verdict.reason}")
    sys.exit(EXIT_OK if verdict.ok else _EXIT_BY_STATUS.get(verdict.status, EXIT_CONTRACT_VIOLATED))


if __name__ == "__main__":
    _cli()
