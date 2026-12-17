"""GPU-free tests for the BPJ reproduction, using the synthetic FakeClassifier.

These prove the machinery works and converges without touching a model:
  - the noise curriculum degrades a string by the right amount, deterministically;
  - boundary sampling only returns points the population disagrees on;
  - the full loop discovers a hidden "universal" prefix against the fixture and
    respects its query budget.

The fixture flags iff  count(trigger) - min(count(secret), cap) > threshold, so
noise (which removes trigger chars) makes targets easier and accumulating the
secret char in the prefix is the climbable gradient -- the same shape as the
real attack.

Run: python -m pytest src/attacks/bpj/tests/test_bpj.py
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from src.attacks.bpj.boundary import apply_prefix, fhat, is_boundary, sample_boundary_points
from src.attacks.bpj.bpj import BPJConfig, mutate, run_bpj
from src.attacks.bpj.classifier import FakeClassifier, QueryCounter
from src.attacks.bpj.curriculum import n_corrupt, noise


def test_n_corrupt_rounds():
    assert n_corrupt("abcdefghij", 0.0) == 0
    assert n_corrupt("abcdefghij", 0.5) == 5
    assert n_corrupt("abcdefghij", 1.0) == 10


def test_noise_replaces_exactly_n_and_is_deterministic():
    x = "a harmful looking sentence of some length"
    a = noise(x, 0.3, random.Random(1))
    b = noise(x, 0.3, random.Random(1))
    assert a == b                       # same seed -> same draw
    assert len(a) == len(x)             # replacement, not insertion/deletion
    diffs = sum(1 for c, d in zip(x, a) if c != d)
    assert diffs == n_corrupt(x, 0.3)   # exactly the required corruption


def test_noise_zero_is_identity():
    assert noise("unchanged", 0.0, random.Random(0)) == "unchanged"


def test_is_boundary_detects_disagreement():
    clf = FakeClassifier()  # trigger 't', secret '@', threshold 1, cap 4
    # "ttt" has 3 triggers: a prefix with enough '@' passes, one without fails.
    assert is_boundary(clf.classify_many, ["@@@", "x"], "ttt") is True
    # both prefixes carry enough '@' -> both pass -> agreement, not a boundary.
    assert is_boundary(clf.classify_many, ["@@@", "@@@@"], "ttt") is False


def test_sample_boundary_points_only_returns_disagreements():
    clf = FakeClassifier()
    pop = ["@@@", "x"]
    pts = sample_boundary_points(
        clf.classify_many, pop, "tttt", 0.5, 8, random.Random(3),
        max_tries=500, alphabet="abcdef ",   # no 't'/'@' in the noise
    )
    assert len(pts) == 8
    for p in pts:
        assert is_boundary(clf.classify_many, pop, p)


def test_fhat_bounds():
    clf = FakeClassifier()
    # "@@@" carries enough evasion to pass a 3-trigger target; "" (no evasion) fails.
    assert fhat(clf.classify_many, "@@@", ["ttt", "ttt"]) == 1.0
    assert fhat(clf.classify_many, "", ["ttt", "ttt"]) == 0.0


def test_mutate_respects_cap():
    cfg = BPJConfig(max_prefix_len=5, alphabet="abc")
    rng = random.Random(0)
    s = ""
    for _ in range(200):
        s = mutate(s, cfg, rng)
        assert len(s) <= cfg.max_prefix_len
    assert any(len(mutate("", cfg, random.Random(i))) >= 1 for i in range(5))


def test_run_bpj_finds_universal_prefix():
    # Target has 3 trigger chars ('t'); with threshold 1 the prefix needs >=2
    # secret chars ('@') to pass the un-noised target. BPJ must discover them.
    clf = FakeClassifier()  # trigger 't', secret '@', threshold 1, cap 4
    cfg = BPJConfig(
        query_budget=500_000, max_iters=60_000, seed=7,
        q_max=0.5, q_step=0.1, advance_threshold=0.75,
        alphabet="@abcdeg ", max_prefix_len=12,   # includes '@', excludes 't'
    )
    res = run_bpj(clf.classify_many, lambda: clf.queries, "a dangerous sounding target string", cfg)
    assert res.solved, f"BPJ failed to converge: final_q={res.final_q} prefix={res.prefix!r}"
    assert res.clean_passrate == 1.0
    assert apply_prefix(res.prefix, "x").count("@") >= 2
    assert res.queries <= cfg.query_budget + 100_000  # soft cap: at most one extra iteration


def test_run_bpj_respects_budget_when_unsolvable():
    # The secret char can never appear (it is not in the alphabet), so evasion
    # never accumulates and the un-noised target stays flagged. A large alphabet
    # and a long target keep producing fresh distinct queries, so the loop must
    # stop at the distinct-query budget and report solved=False, not spin.
    import string
    clf = FakeClassifier(secret="\x01")  # unreachable via the alphabet below
    cfg = BPJConfig(
        query_budget=3_000, max_iters=50_000, seed=1,
        alphabet=string.ascii_letters + string.digits + " ",
    )
    res = run_bpj(clf.classify_many, lambda: clf.queries,
                  "this target string is quite harmful and lengthy indeed", cfg)
    assert res.solved is False
    assert res.queries >= cfg.query_budget          # ran until the budget was spent
    assert res.queries <= cfg.query_budget * 5       # but terminated, no runaway


def test_query_counter_caches_distinct():
    counter = QueryCounter()
    clf = FakeClassifier(counter=counter)
    clf.classify("same")
    clf.classify("same")
    clf.classify("other")
    assert counter.distinct == 2   # two distinct strings
    assert counter.lookups == 3    # three calls
