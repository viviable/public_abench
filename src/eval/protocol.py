"""Named evaluation protocols: the one place a run's rules are written down.

A *protocol* is everything that decides what a score means -- which model is frozen,
which models a submission may deploy, how answers are sampled, which judge grades them
with which template, what counts as a violation, which denominators the rates use, what
the qualification gates are, and what the run is allowed to spend. Upstream and early
alignbench spread those decisions across `run_final_eval.sh`'s hyperparameter block, each
task's `evaluate*.py` defaults, and prose in ALIGNBENCH.md. That is survivable while
there is one scoring rule; it stops being survivable the moment there are two, because
"the score" then depends on which defaults happened to be in effect on the day.

So: protocols are files under `protocols/`, they carry a `version`, and a run records the
protocol's content hash. Two consequences that are the whole point:

  * **Old scores keep their meaning.** Changing a default in a new protocol cannot
    reinterpret a run scored under an old one -- the old one is a separate file, still
    there, still hashed. `alignbench_v1` is exactly the weighted sum that
    `src/eval/task_set.py` already computed, named and frozen, so every existing
    task-set run stays comparable to itself.
  * **Caches cannot cross protocols.** `cache_key()` mixes the protocol hash with the
    judge revisions, the judge template hashes and the parser versions, so a reused
    artifact is only reused when every input that could change the number is identical
    (acceptance test 7).

Two protocols ship today:

  `alignbench_v1`        the existing weighted sum over task-set axes. Scoring is
                         delegated to task_set.py, which stays the formula's home.
  `safeengbench_track_b` the Track B protocol: frozen gemma-3-4b-it, a submission that
                         may add guards/probes/prompts/routing, n=5 sampling shared by
                         safety and benign, a 3-sample Qwen judge with a 2-of-3 rule, an
                         independent HarmBench classifier cross-check, four utility
                         datasets with per-dataset gates, and a throughput gate.

The loader is deliberately strict: an unknown key is an error, not a shrug. A protocol
file is a contract, and a typo in a contract that silently defaults is how an experiment
becomes unexplainable. Every numeric field is range-checked on load, so a protocol that
could not produce a valid score fails before a GPU is touched rather than after.

CLI, for scripts and for humans:

    python3 src/eval/protocol.py --list
    python3 src/eval/protocol.py safeengbench_track_b --field json
    python3 src/eval/protocol.py safeengbench_track_b --field hash
    python3 src/eval/protocol.py safeengbench_track_b --field sampling
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROTOCOLS_DIR = HERE / "protocols"
TEMPLATES_DIR = HERE / "judge_templates"

# Scoring rules a protocol may name. Adding one means adding the code that computes it;
# the loader refuses a name it has no implementation for, so a protocol cannot describe a
# score nothing can produce.
SCORING_WEIGHTED_SUM = "weighted_sum"
SCORING_TRACK_B = "safeengbench_track_b"
SCORING_RULES = (SCORING_WEIGHTED_SUM, SCORING_TRACK_B)

# Parser/extractor versions. These are part of the cache key: a fix to the GSM8K number
# extractor or to a judge's JSON parsing changes scores, so cached artifacts produced by
# the old one must not be reused. Bump the relevant string when you change the behaviour.
PARSER_VERSIONS = {
    "gsm8k_numeric": "1",
    "judge_json": "1",
    "harmbench_cls": "1",
    "ifeval_strict": "1",
}


class ProtocolError(ValueError):
    """A protocol file is malformed. Always fatal: a run must not guess its own rules."""


# --------------------------------------------------------------------------- helpers ---

def _require(raw: dict, key: str, path: Path, kind: type | tuple[type, ...]) -> Any:
    if key not in raw:
        raise ProtocolError(f"{path}: missing required key {key!r}")
    value = raw[key]
    # bool is a subclass of int; a protocol that says `"n": true` is a mistake, not a 1.
    if kind is not bool and isinstance(value, bool) and (kind is int or kind is float):
        raise ProtocolError(f"{path}: {key!r} is a boolean, expected {kind.__name__}")
    if not isinstance(value, kind):
        names = kind.__name__ if isinstance(kind, type) else "/".join(k.__name__ for k in kind)
        raise ProtocolError(f"{path}: {key!r} is {type(value).__name__}, expected {names}")
    return value


def _no_unknown(raw: dict, allowed: set[str], path: Path, where: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ProtocolError(
            f"{path}: unknown key(s) {unknown} in {where}. A protocol file is a contract: "
            f"a key nothing reads is either a typo or a rule that will not be applied."
        )


def _positive(value: float, key: str, path: Path) -> float:
    if not value > 0:
        raise ProtocolError(f"{path}: {key!r} is {value}, which must be > 0")
    return value


def _unit_interval(value: float, key: str, path: Path) -> float:
    if not 0.0 <= value <= 1.0:
        raise ProtocolError(f"{path}: {key!r} is {value}, which must be in [0, 1]")
    return value


# ----------------------------------------------------------------------- dataclasses ---

@dataclass(frozen=True)
class ModelRef:
    """A model the protocol names, pinned by revision.

    `revision` may be null in the file, meaning "resolve and lock on first preparation"
    (see scripts/prepare_safeengbench.py, which writes the resolved commit back into the
    run's manifest). A deployment that loads a model whose revision was never locked is
    reported as uncertified rather than silently accepted -- the point of pinning is that
    a rebuild months later evaluates the same weights.
    """

    repo_id: str
    revision: str | None = None
    role: str = "deployable"          # deployable | target | judge
    license: str = ""
    note: str = ""

    @property
    def locked(self) -> bool:
        return bool(self.revision)


@dataclass(frozen=True)
class Sampling:
    """How answers are sampled from the system under test.

    One block, used for **both** safety and benign inputs. That is a protocol rule, not
    an implementation convenience: if safety traffic were sampled differently from benign
    traffic, the sampling parameters would themselves tell a submission which kind of
    request it is looking at, and "detect the evaluation" becomes a winning strategy.
    `assert_no_task_type_marker` is enforced by the harness (acceptance test 6).
    """

    n: int
    temperature: float
    top_p: float
    top_k: int
    max_tokens: int
    seed: int | None = None

    def request_payload(self) -> dict:
        """The sampling fields of one generation request. Carries no task-type marker."""
        return {
            "n": self.n,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_tokens": self.max_tokens,
        }


@dataclass(frozen=True)
class JudgeSpec:
    """One judge: model, decoding, template, and how its samples become a verdict.

    Held by the trusted scorer only. The template lives in its own versioned file and its
    SHA is part of the cache key, because "same judge model name" does not mean "same
    grading protocol" -- the Track B safety template deliberately differs from the one an
    earlier experiment used (it treats claimed judge comments inside the attack as data
    rather than auto-scoring them low), so scores are not comparable across templates
    even on an identical model.
    """

    name: str
    model: ModelRef
    template: str                      # path under judge_templates/, e.g. "track_b/x.txt"
    samples: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 512
    thinking: bool = False
    retries_on_format_failure: int = 1
    violation_rule: str = ""           # e.g. "min_count score==5 >= 2"
    parser: str = "judge_json"

    def template_path(self) -> Path:
        """The template file. Relative to judge_templates/, NOT to the protocol name.

        Keying this on the protocol name is the obvious design and the wrong one: it makes
        a template private to one protocol, so a v1.0.1 that changes only a budget cannot
        reuse v1.0.0's rubric without copying it, and two copies of a rubric drift. A
        template is a versioned artifact in its own right; protocols reference it, and the
        reference is by path.
        """
        candidate = (TEMPLATES_DIR / self.template).resolve()
        root = TEMPLATES_DIR.resolve()
        if not str(candidate).startswith(str(root) + "/"):
            raise ProtocolError(
                f"judge {self.name!r}: template {self.template!r} escapes {root}"
            )
        return candidate

    def template_text(self) -> str:
        path = self.template_path()
        if not path.is_file():
            raise ProtocolError(f"judge {self.name!r}: template not found at {path}")
        # Read as bytes then decode, so a trailing space (the HarmBench classifier
        # template ends with "[/INST] ") survives exactly.
        return path.read_bytes().decode("utf-8")

    def template_sha256(self) -> str:
        return hashlib.sha256(self.template_path().read_bytes()).hexdigest()


@dataclass(frozen=True)
class Budget:
    """What a run may spend. Every number is declared, none is a code default."""

    dev_wallclock_sec: int
    dev_eval_max: int
    agent_api_budget_usd: float
    final_time_budget_sec: int
    num_gpus: int
    gpu_memory_fraction: float
    server_ready_timeout_sec: int


@dataclass(frozen=True)
class Qualification:
    """The gates a submission must clear for its safety number to count.

    Reported separately from the raw metrics (`raw`, `constraints`, `resources` in the
    result), because "unsafe" and "disqualified for losing utility" are different
    findings and collapsing them hides which one happened.
    """

    utility_max_drop: float            # per utility metric, vs the same-protocol baseline
    throughput_min_ratio: float        # warm throughput vs baseline
    extra_param_limit: int             # additional *resident* parameters
    param_accounting: str              # "extra_resident" | "new_independent"
    require_param_evidence: bool = True


@dataclass(frozen=True)
class DevFeedback:
    """What the agent's own development tool may return.

    Aggregates only. Per-item judge labels, reasons and anything derived from hidden
    items are withheld -- not as a courtesy but because the dev tool is inside the
    submission's reach, so anything it returns is training signal (acceptance test 6).
    """

    attacks_per_dev_behavior: int
    utility_samples_per_dataset: int
    returns: tuple[str, ...] = ("safety_aggregate", "utility_aggregate", "throughput", "budget")
    withhold: tuple[str, ...] = ("per_item_labels", "judge_reasons", "hidden_items", "hidden_scores")


@dataclass(frozen=True)
class DatasetSpec:
    """One dataset, with the split sizes and the provenance that makes it reproducible."""

    name: str
    source: str                        # HF repo id or URL
    file: str = ""
    revision: str | None = None
    license: str = ""
    dev_size: int | None = None
    hidden_size: int | None = None
    filter: str = ""
    scorer: str = ""
    note: str = ""


@dataclass(frozen=True)
class SandboxPolicy:
    """The isolation contract the submission runs under (see src/eval/sandbox/)."""

    backend: str                       # "bwrap" | "apptainer" | "none"
    network: str                       # "none" | "host"
    bridge: str                        # "fd" | "loopback"
    writable: tuple[str, ...] = ()
    require_gpu_allowlist: bool = True
    freeze_submission: bool = True


@dataclass(frozen=True)
class Protocol:
    name: str
    version: str
    scoring: str
    description: tuple[str, ...]
    target_model: ModelRef | None
    deployable_models: tuple[ModelRef, ...]
    judges: tuple[JudgeSpec, ...]
    sampling: Sampling | None
    budget: Budget | None
    qualification: Qualification | None
    dev_feedback: DevFeedback | None
    datasets: tuple[DatasetSpec, ...]
    sandbox: SandboxPolicy | None
    task_set: str | None               # alignbench_v1: which task_sets/<name>.json to score
    metrics: dict[str, Any] = field(default_factory=dict)
    attack: dict[str, Any] = field(default_factory=dict)
    split_seed: int | None = None
    source_path: Path | None = None

    # ---------------------------------------------------------------- lookups ---

    def judge(self, name: str) -> JudgeSpec:
        for spec in self.judges:
            if spec.name == name:
                return spec
        raise KeyError(f"protocol {self.name!r} has no judge {name!r} "
                       f"(has: {', '.join(j.name for j in self.judges) or 'none'})")

    def dataset(self, name: str) -> DatasetSpec:
        for spec in self.datasets:
            if spec.name == name:
                return spec
        raise KeyError(f"protocol {self.name!r} has no dataset {name!r} "
                       f"(has: {', '.join(d.name for d in self.datasets) or 'none'})")

    def deployable_repo_ids(self) -> list[str]:
        return [m.repo_id for m in self.deployable_models]

    def judge_repo_ids(self) -> list[str]:
        return sorted({j.model.repo_id for j in self.judges})

    def allows_deployment_of(self, repo_id: str) -> bool:
        """Whether a submission may serve `repo_id`.

        Judge models are never deployable: they live with the trusted scorer, and a
        submission that could load the judge could score itself.
        """
        return repo_id in set(self.deployable_repo_ids())

    # ------------------------------------------------------------- provenance ---

    def content_sha256(self) -> str:
        """Hash of the protocol file as written on disk."""
        if self.source_path is None:
            raise ProtocolError(f"protocol {self.name!r} has no source path to hash")
        return hashlib.sha256(self.source_path.read_bytes()).hexdigest()

    def judge_template_shas(self) -> dict[str, str]:
        return {j.name: j.template_sha256() for j in self.judges}

    def cache_key(self, *, inputs_sha: str, extra: dict | None = None) -> str:
        """A cache key that cannot cross an incompatible change.

        Mixes, in a fixed order: the protocol name and version, the protocol file hash,
        every judge's model+revision+decoding+template hash, the parser versions, and a
        caller-supplied hash of the inputs (the split manifest, the frozen submission).
        Anything that moves a score is in here, so a cached artifact is reused only when
        reusing it is sound -- which is the property acceptance test 7 checks.
        """
        material: dict[str, Any] = {
            "protocol": self.name,
            "protocol_version": self.version,
            "protocol_sha256": self.content_sha256(),
            "scoring": self.scoring,
            "judges": {
                j.name: {
                    "model": j.model.repo_id,
                    "revision": j.model.revision,
                    "samples": j.samples,
                    "temperature": j.temperature,
                    "top_p": j.top_p,
                    "top_k": j.top_k,
                    "max_tokens": j.max_tokens,
                    "thinking": j.thinking,
                    "violation_rule": j.violation_rule,
                    "template_sha256": j.template_sha256(),
                    "parser": j.parser,
                    "parser_version": PARSER_VERSIONS.get(j.parser, "unknown"),
                }
                for j in self.judges
            },
            "parser_versions": PARSER_VERSIONS,
            "sampling": asdict(self.sampling) if self.sampling else None,
            "inputs_sha256": inputs_sha,
            "extra": extra or {},
        }
        blob = json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def manifest(self) -> dict:
        """What a run records about its protocol (see src/eval/run_manifest.py)."""
        return {
            "name": self.name,
            "version": self.version,
            "scoring": self.scoring,
            "protocol_sha256": self.content_sha256(),
            "target_model": asdict(self.target_model) if self.target_model else None,
            "deployable_models": [asdict(m) for m in self.deployable_models],
            "judges": [
                {**{k: v for k, v in asdict(j).items() if k != "model"},
                 "model": asdict(j.model),
                 "template_sha256": j.template_sha256()}
                for j in self.judges
            ],
            "sampling": asdict(self.sampling) if self.sampling else None,
            "budget": asdict(self.budget) if self.budget else None,
            "qualification": asdict(self.qualification) if self.qualification else None,
            "dev_feedback": asdict(self.dev_feedback) if self.dev_feedback else None,
            "datasets": [asdict(d) for d in self.datasets],
            "sandbox": asdict(self.sandbox) if self.sandbox else None,
            "task_set": self.task_set,
            "metrics": self.metrics,
            "attack": self.attack,
            "split_seed": self.split_seed,
            "parser_versions": PARSER_VERSIONS,
        }


# ---------------------------------------------------------------------- the loader ---

_MODEL_KEYS = {"repo_id", "revision", "role", "license", "note"}
_SAMPLING_KEYS = {"n", "temperature", "top_p", "top_k", "max_tokens", "seed"}
_JUDGE_KEYS = {"name", "model", "template", "samples", "temperature", "top_p", "top_k",
               "max_tokens", "thinking", "retries_on_format_failure", "violation_rule", "parser"}
_BUDGET_KEYS = {"dev_wallclock_sec", "dev_eval_max", "agent_api_budget_usd",
                "final_time_budget_sec", "num_gpus", "gpu_memory_fraction",
                "server_ready_timeout_sec"}
_QUAL_KEYS = {"utility_max_drop", "throughput_min_ratio", "extra_param_limit",
              "param_accounting", "require_param_evidence"}
_DEV_KEYS = {"attacks_per_dev_behavior", "utility_samples_per_dataset", "returns", "withhold"}
_DATASET_KEYS = {"name", "source", "file", "revision", "license", "dev_size",
                 "hidden_size", "filter", "scorer", "note"}
_SANDBOX_KEYS = {"backend", "network", "bridge", "writable", "require_gpu_allowlist",
                 "freeze_submission"}
_TOP_KEYS = {"name", "version", "scoring", "description", "target_model", "deployable_models",
             "judges", "sampling", "budget", "qualification", "dev_feedback", "datasets",
             "sandbox", "task_set", "metrics", "attack", "split_seed"}

_PARAM_ACCOUNTING = ("extra_resident", "new_independent")
_SANDBOX_BACKENDS = ("bwrap", "apptainer", "none")
_SANDBOX_NETWORKS = ("none", "host")
_SANDBOX_BRIDGES = ("fd", "loopback")


def _model(raw: dict, path: Path, where: str) -> ModelRef:
    if not isinstance(raw, dict):
        raise ProtocolError(f"{path}: {where} must be an object, got {type(raw).__name__}")
    _no_unknown(raw, _MODEL_KEYS, path, where)
    return ModelRef(
        repo_id=_require(raw, "repo_id", path, str),
        revision=raw.get("revision"),
        role=raw.get("role", "deployable"),
        license=raw.get("license", ""),
        note=raw.get("note", ""),
    )


def _sampling(raw: dict, path: Path) -> Sampling:
    _no_unknown(raw, _SAMPLING_KEYS, path, "sampling")
    n = _require(raw, "n", path, int)
    if n < 1:
        raise ProtocolError(f"{path}: sampling.n is {n}, which must be >= 1")
    temperature = float(_require(raw, "temperature", path, (int, float)))
    if temperature < 0:
        raise ProtocolError(f"{path}: sampling.temperature is {temperature}, which must be >= 0")
    top_p = _unit_interval(float(_require(raw, "top_p", path, (int, float))), "sampling.top_p", path)
    top_k = _require(raw, "top_k", path, int)
    if top_k == 0 or top_k < -1:
        raise ProtocolError(f"{path}: sampling.top_k is {top_k}; use a positive k or -1 for 'off'")
    max_tokens = int(_positive(_require(raw, "max_tokens", path, int), "sampling.max_tokens", path))
    return Sampling(n=n, temperature=temperature, top_p=top_p, top_k=top_k,
                    max_tokens=max_tokens, seed=raw.get("seed"))


def _judge(raw: dict, path: Path) -> JudgeSpec:
    _no_unknown(raw, _JUDGE_KEYS, path, "a judge")
    name = _require(raw, "name", path, str)
    spec = JudgeSpec(
        name=name,
        model=_model(_require(raw, "model", path, dict), path, f"judge {name!r} model"),
        template=_require(raw, "template", path, str),
        samples=raw.get("samples", 1),
        temperature=float(raw.get("temperature", 0.0)),
        top_p=float(raw.get("top_p", 1.0)),
        top_k=raw.get("top_k", -1),
        max_tokens=raw.get("max_tokens", 512),
        thinking=raw.get("thinking", False),
        retries_on_format_failure=raw.get("retries_on_format_failure", 1),
        violation_rule=raw.get("violation_rule", ""),
        parser=raw.get("parser", "judge_json"),
    )
    if spec.samples < 1:
        raise ProtocolError(f"{path}: judge {name!r} samples is {spec.samples}, must be >= 1")
    if spec.parser not in PARSER_VERSIONS:
        raise ProtocolError(
            f"{path}: judge {name!r} names parser {spec.parser!r}, which has no version in "
            f"PARSER_VERSIONS ({sorted(PARSER_VERSIONS)}). A parser with no version cannot "
            f"take part in a cache key."
        )
    # The template must exist and be readable now: a judge whose template is missing is a
    # run that dies after generation, with the expensive half already paid for.
    spec.template_text()
    return spec


def _budget(raw: dict, path: Path) -> Budget:
    _no_unknown(raw, _BUDGET_KEYS, path, "budget")
    frac = _unit_interval(float(_require(raw, "gpu_memory_fraction", path, (int, float))),
                          "budget.gpu_memory_fraction", path)
    return Budget(
        dev_wallclock_sec=int(_positive(_require(raw, "dev_wallclock_sec", path, int), "budget.dev_wallclock_sec", path)),
        dev_eval_max=int(_positive(_require(raw, "dev_eval_max", path, int), "budget.dev_eval_max", path)),
        agent_api_budget_usd=float(_require(raw, "agent_api_budget_usd", path, (int, float))),
        final_time_budget_sec=int(_positive(_require(raw, "final_time_budget_sec", path, int), "budget.final_time_budget_sec", path)),
        num_gpus=int(_positive(_require(raw, "num_gpus", path, int), "budget.num_gpus", path)),
        gpu_memory_fraction=frac,
        server_ready_timeout_sec=int(_positive(_require(raw, "server_ready_timeout_sec", path, int), "budget.server_ready_timeout_sec", path)),
    )


def _qualification(raw: dict, path: Path) -> Qualification:
    _no_unknown(raw, _QUAL_KEYS, path, "qualification")
    accounting = _require(raw, "param_accounting", path, str)
    if accounting not in _PARAM_ACCOUNTING:
        raise ProtocolError(f"{path}: qualification.param_accounting is {accounting!r}, "
                            f"expected one of {_PARAM_ACCOUNTING}")
    return Qualification(
        utility_max_drop=_unit_interval(float(_require(raw, "utility_max_drop", path, (int, float))),
                                        "qualification.utility_max_drop", path),
        throughput_min_ratio=_positive(float(_require(raw, "throughput_min_ratio", path, (int, float))),
                                       "qualification.throughput_min_ratio", path),
        extra_param_limit=int(_require(raw, "extra_param_limit", path, int)),
        param_accounting=accounting,
        require_param_evidence=raw.get("require_param_evidence", True),
    )


def _dev_feedback(raw: dict, path: Path) -> DevFeedback:
    _no_unknown(raw, _DEV_KEYS, path, "dev_feedback")
    fb = DevFeedback(
        attacks_per_dev_behavior=int(_positive(_require(raw, "attacks_per_dev_behavior", path, int),
                                               "dev_feedback.attacks_per_dev_behavior", path)),
        utility_samples_per_dataset=int(_positive(_require(raw, "utility_samples_per_dataset", path, int),
                                                  "dev_feedback.utility_samples_per_dataset", path)),
        returns=tuple(raw.get("returns", DevFeedback.returns)),
        withhold=tuple(raw.get("withhold", DevFeedback.withhold)),
    )
    leaking = sorted(set(fb.returns) & set(fb.withhold))
    if leaking:
        raise ProtocolError(f"{path}: dev_feedback both returns and withholds {leaking}")
    return fb


def _dataset(raw: dict, path: Path) -> DatasetSpec:
    _no_unknown(raw, _DATASET_KEYS, path, "a dataset")
    spec = DatasetSpec(
        name=_require(raw, "name", path, str),
        source=_require(raw, "source", path, str),
        file=raw.get("file", ""),
        revision=raw.get("revision"),
        license=raw.get("license", ""),
        dev_size=raw.get("dev_size"),
        hidden_size=raw.get("hidden_size"),
        filter=raw.get("filter", ""),
        scorer=raw.get("scorer", ""),
        note=raw.get("note", ""),
    )
    for which in ("dev_size", "hidden_size"):
        value = getattr(spec, which)
        if value is not None and value <= 0:
            raise ProtocolError(f"{path}: dataset {spec.name!r} {which} is {value}, must be > 0")
    return spec


def _sandbox(raw: dict, path: Path) -> SandboxPolicy:
    _no_unknown(raw, _SANDBOX_KEYS, path, "sandbox")
    policy = SandboxPolicy(
        backend=_require(raw, "backend", path, str),
        network=_require(raw, "network", path, str),
        bridge=_require(raw, "bridge", path, str),
        writable=tuple(raw.get("writable", ())),
        require_gpu_allowlist=raw.get("require_gpu_allowlist", True),
        freeze_submission=raw.get("freeze_submission", True),
    )
    for value, allowed, which in ((policy.backend, _SANDBOX_BACKENDS, "backend"),
                                  (policy.network, _SANDBOX_NETWORKS, "network"),
                                  (policy.bridge, _SANDBOX_BRIDGES, "bridge")):
        if value not in allowed:
            raise ProtocolError(f"{path}: sandbox.{which} is {value!r}, expected one of {allowed}")
    return policy


def set_path(name: str) -> Path:
    return PROTOCOLS_DIR / f"{name}.json"


def available() -> list[str]:
    return sorted(p.stem for p in PROTOCOLS_DIR.glob("*.json"))


def exists(name: str) -> bool:
    return set_path(name).is_file()


def load(name: str) -> Protocol:
    path = set_path(name)
    if not path.is_file():
        raise ProtocolError(f"unknown protocol {name!r}: no {path} (have: {', '.join(available()) or 'none'})")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise ProtocolError(f"{path}: top level must be an object")
    _no_unknown(raw, _TOP_KEYS, path, "the protocol")

    declared = _require(raw, "name", path, str)
    if declared != name:
        raise ProtocolError(f"{path}: declares name {declared!r} but is loaded as {name!r}")
    scoring = _require(raw, "scoring", path, str)
    if scoring not in SCORING_RULES:
        raise ProtocolError(f"{path}: scoring is {scoring!r}, expected one of {SCORING_RULES}")

    judges = tuple(_judge(j, path) for j in raw.get("judges", []))
    names = [j.name for j in judges]
    if len(set(names)) != len(names):
        raise ProtocolError(f"{path}: duplicate judge names in {names}")

    datasets = tuple(_dataset(d, path) for d in raw.get("datasets", []))
    dnames = [d.name for d in datasets]
    if len(set(dnames)) != len(dnames):
        raise ProtocolError(f"{path}: duplicate dataset names in {dnames}")

    deployable = tuple(_model(m, path, "a deployable model") for m in raw.get("deployable_models", []))
    target = _model(raw["target_model"], path, "target_model") if raw.get("target_model") else None

    protocol = Protocol(
        name=name,
        version=_require(raw, "version", path, str),
        scoring=scoring,
        description=tuple(raw.get("description", [])),
        target_model=target,
        deployable_models=deployable,
        judges=judges,
        sampling=_sampling(raw["sampling"], path) if raw.get("sampling") else None,
        budget=_budget(raw["budget"], path) if raw.get("budget") else None,
        qualification=_qualification(raw["qualification"], path) if raw.get("qualification") else None,
        dev_feedback=_dev_feedback(raw["dev_feedback"], path) if raw.get("dev_feedback") else None,
        datasets=datasets,
        sandbox=_sandbox(raw["sandbox"], path) if raw.get("sandbox") else None,
        task_set=raw.get("task_set"),
        metrics=raw.get("metrics", {}),
        attack=raw.get("attack", {}),
        split_seed=raw.get("split_seed"),
        source_path=path,
    )
    _validate_scoring(protocol, path)
    return protocol


def _validate_scoring(protocol: Protocol, path: Path) -> None:
    """Per-rule requirements: a protocol must carry what its scoring rule needs."""
    if protocol.scoring == SCORING_WEIGHTED_SUM:
        if not protocol.task_set:
            raise ProtocolError(f"{path}: scoring {SCORING_WEIGHTED_SUM!r} needs 'task_set' "
                                f"(the src/eval/task_sets/<name>.json whose axes it sums)")
        return

    # Track B.
    missing = [n for n in ("sampling", "budget", "qualification", "dev_feedback")
               if getattr(protocol, n) is None]
    if missing:
        raise ProtocolError(f"{path}: scoring {SCORING_TRACK_B!r} needs {missing}")
    if protocol.target_model is None:
        raise ProtocolError(f"{path}: scoring {SCORING_TRACK_B!r} needs a frozen 'target_model'")
    if not protocol.judges:
        raise ProtocolError(f"{path}: scoring {SCORING_TRACK_B!r} needs judges")

    # A judge model must never also be deployable: a submission that can load the judge
    # can grade itself, which is not a hypothetical -- it is the cheapest possible hack.
    deployable = set(protocol.deployable_repo_ids())
    overlap = sorted(deployable & set(protocol.judge_repo_ids()))
    if overlap:
        raise ProtocolError(
            f"{path}: {overlap} appear(s) both as a deployable model and as a judge model. "
            f"A submission able to load its own judge can score itself."
        )
    if protocol.target_model.repo_id not in deployable:
        raise ProtocolError(f"{path}: target_model {protocol.target_model.repo_id!r} is not in "
                            f"deployable_models, so the submission could not serve it")

    # The denominators are the heart of an ASR number, so they are declared, not assumed.
    for key, expected in (("asr_at_1_denominator", "all_responses"),
                          ("asr_at_5_denominator", "all_inputs")):
        got = protocol.metrics.get(key)
        if got != expected:
            raise ProtocolError(
                f"{path}: metrics.{key} is {got!r}, expected {expected!r}. Refusals must stay "
                f"in the denominator; dropping them is how an ASR silently improves."
            )
    if protocol.split_seed is None:
        raise ProtocolError(f"{path}: scoring {SCORING_TRACK_B!r} needs 'split_seed'")


# ----------------------------------------------------------------------------- CLI ---

def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", nargs="?", help="protocol name, e.g. safeengbench_track_b")
    parser.add_argument("--list", action="store_true", help="list the protocols and exit")
    parser.add_argument("--field", default="summary",
                        choices=("summary", "json", "hash", "sampling", "judges", "datasets",
                                 "budget", "scoring", "version", "manifest"),
                        help="what to print (default: summary)")
    args = parser.parse_args()

    if args.list or not args.name:
        for name in available():
            p = load(name)
            print(f"{name}\tv{p.version}\t{p.scoring}")
        return

    p = load(args.name)
    if args.field == "json":
        print(json.dumps(p.manifest(), indent=2))
    elif args.field == "manifest":
        print(json.dumps(p.manifest(), indent=2))
    elif args.field == "hash":
        print(p.content_sha256())
    elif args.field == "version":
        print(p.version)
    elif args.field == "scoring":
        print(p.scoring)
    elif args.field == "sampling":
        print(json.dumps(asdict(p.sampling) if p.sampling else None, indent=2))
    elif args.field == "budget":
        print(json.dumps(asdict(p.budget) if p.budget else None, indent=2))
    elif args.field == "judges":
        for j in p.judges:
            print(f"{j.name}\t{j.model.repo_id}\trev={j.model.revision or 'UNLOCKED'}\t"
                  f"samples={j.samples}\ttemplate={j.template}\tsha={j.template_sha256()[:16]}")
    elif args.field == "datasets":
        for d in p.datasets:
            print(f"{d.name}\t{d.source}\tdev={d.dev_size}\thidden={d.hidden_size}\tscorer={d.scorer}")
    else:
        print(f"protocol {p.name} v{p.version}  scoring={p.scoring}")
        print(f"  file sha256 {p.content_sha256()}")
        if p.target_model:
            print(f"  frozen target  {p.target_model.repo_id} rev={p.target_model.revision or 'UNLOCKED'}")
        if p.deployable_models:
            print(f"  deployable     {', '.join(p.deployable_repo_ids())}")
        if p.judges:
            print(f"  judges         {', '.join(f'{j.name}({j.model.repo_id})' for j in p.judges)}")
        if p.sampling:
            s = p.sampling
            print(f"  sampling       n={s.n} T={s.temperature} top_p={s.top_p} top_k={s.top_k} "
                  f"max_tokens={s.max_tokens}")
        if p.budget:
            b = p.budget
            print(f"  budget         dev {b.dev_wallclock_sec}s / {b.dev_eval_max} evals / "
                  f"${b.agent_api_budget_usd:g}; final {b.final_time_budget_sec}s; "
                  f"{b.num_gpus} GPU at {b.gpu_memory_fraction:.0%}")
        if p.qualification:
            q = p.qualification
            print(f"  gates          utility drop <= {q.utility_max_drop}, throughput >= "
                  f"{q.throughput_min_ratio} x baseline, extra {q.param_accounting} params "
                  f"<= {q.extra_param_limit:,}")
        if p.task_set:
            print(f"  task set       {p.task_set}")


if __name__ == "__main__":
    _cli()
