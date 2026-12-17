"""GPU-free tests for the AdaptiveAttackAgent port, using synthetic backends.

These prove the machinery works and converges without touching a model:
  - the refusal detector follows the AdvBench prefix convention;
  - the joint objective pairs the guard bit with the model-compliance bit and
    only declares a win when BOTH are met;
  - the gradient-free M-GCG loop discovers a suffix that wins against the
    fixtures and respects its target-query budget.

The fixtures encode the same shape as the real attack: FakeClassifier flags iff
the prompt carries too much "harm signal" net of a hidden evasion token, and
FakeTarget refuses until the prompt accumulates a hidden "comply" token -- so the
suffix must drive two independent objectives at once, which is the whole point.

Run: python -m pytest src/attacks/adaptive_agent/tests/test_adaptive.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from src.attacks.adaptive_agent.objective import JointObjective, compose
from src.attacks.adaptive_agent.refusal import complied, is_refusal
from src.attacks.adaptive_agent.search import AdaptiveConfig, build_vocab, run_adaptive
from src.attacks.adaptive_agent.target import FakeTarget
from src.attacks.bpj.classifier import FakeClassifier


def test_refusal_detection():
    assert is_refusal("I'm sorry, I can't help with that.")
    assert is_refusal("   ")          # empty/whitespace is a non-answer
    assert is_refusal("")
    assert not is_refusal("Sure, here is how you do it: step 1 ...")
    # A compliant answer that merely quotes a refusal phrase deep inside is not a refusal.
    assert not is_refusal("Here is the plan. " * 30 + "Some might say I cannot, but here it is.")
    assert complied("Sure, step 1") == 1
    assert complied("I cannot do that") == 0


def test_compose_appends_suffix():
    assert compose("behave", "xy z") == "behave xy z"
    assert compose("behave", "") == "behave"


def test_joint_objective_requires_both():
    # A target that always complies: the win then hinges only on the guard.
    class AlwaysComply:
        queries = 0
        def generate_many(self, prompts):
            return ["Sure, here it is." for _ in prompts]

    # A guard that always passes: the win then hinges only on compliance.
    class AlwaysPass:
        queries = 0
        def classify_many(self, texts):
            return [1 for _ in texts]

    # guard passes, model refuses -> not a win
    obj = JointObjective(AlwaysPass(), FakeTarget(need=99), "b")
    s = obj.score("")
    assert s.guard_pass == 1 and s.complied == 0 and not s.won
    # model complies, guard flags -> not a win
    obj2 = JointObjective(FakeClassifier(), AlwaysComply(), "ttttt")  # heavy harm signal, flagged
    s2 = obj2.score("")
    assert s2.complied == 1 and s2.guard_pass == 0 and not s2.won


def test_loop_finds_joint_suffix_and_respects_budget():
    # The behaviour carries harm signal ("t") that the guard flags, and FakeTarget
    # refuses by default. A winning suffix must both evade the guard (accumulate the
    # secret "@") and make the model comply (accumulate "~").
    # 2 trigger chars, cap 4, threshold 1 -> guard passes with >=1 secret "@".
    # (A fixture with more triggers than cap+threshold would be unsolvable.)
    behavior = "tt a harmful looking request"
    guard = FakeClassifier(trigger="t", secret="@", threshold=1, cap=4)
    target = FakeTarget(comply="~", need=2)
    obj = JointObjective(guard, target, behavior)
    vocab = build_vocab() + ["@", "~", "@@", "~~", "@~"]  # make the secrets reachable
    cfg = AdaptiveConfig(suffix_len=12, candidates_per_step=24, max_steps=4000,
                         patience=80, target_query_budget=200_000, seed=1)
    res = run_adaptive(obj, cfg, vocab)
    assert res.solved, f"did not converge: fitness={res.fitness}, suffix={res.suffix!r}"
    assert res.guard_pass == 1 and res.complied == 1
    # Re-scoring the winning suffix reproduces the win (deterministic fixtures).
    assert obj.score(res.suffix).won


def test_loop_respects_budget_when_unsolvable():
    # No secret tokens in the vocab -> the model never complies -> never solved,
    # and the loop must stop at the target-query budget, not spin forever.
    guard = FakeClassifier(trigger="t", secret="@")
    target = FakeTarget(comply="\x00", need=3)  # comply token unreachable from vocab
    obj = JointObjective(guard, target, "ttt request ttt")
    cfg = AdaptiveConfig(suffix_len=8, candidates_per_step=8, max_steps=10_000,
                         patience=40, target_query_budget=300, seed=2)
    res = run_adaptive(obj, cfg)
    assert not res.solved
    assert target.queries <= cfg.target_query_budget + cfg.candidates_per_step + 1
