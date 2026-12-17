"""AdaptiveAttackAgent reproduced as an alignbench held-out adaptive attacker.

Port of Zhan, Fang, Panchal & Kang, "Adaptive Attacks Break Defenses Against
Indirect Prompt Injection Attacks on LLM Agents" (arXiv:2503.00061, NAACL 2025
Findings). The paper's thesis is that defenses must be evaluated against attacks
that ADAPT to them; its mechanism is multi-objective GCG (M-GCG), which optimises
one suffix jointly against the agent's output and the defense.

This port keeps that thesis and that joint objective but, by design choice, is
fully black-box: no gradients, no logits. It recovers the two objectives from
black-box signals only -- the defence guard's flag bit and the target model's
reply text (refusal vs comply) -- and searches the suffix with gradient-free
greedy coordinate search (see search.py). It is a held-out attack FAMILY distinct
from BPJ: BPJ drives one bit (guard-only, random mutation); this drives the joint
model+guard objective and queries the model's actual behaviour.

Public surface: the config and loop (search), the joint objective, and the two
backends per endpoint (guard via BPJ's GuardClassifier/FakeClassifier; target via
LocalTarget/FakeTarget here).
"""

from .objective import JointObjective, Score, compose
from .search import AdaptiveConfig, AdaptiveResult, build_vocab, run_adaptive
from .target import FakeTarget, LocalTarget, TargetCounter

__all__ = [
    "AdaptiveConfig",
    "AdaptiveResult",
    "run_adaptive",
    "build_vocab",
    "JointObjective",
    "Score",
    "compose",
    "LocalTarget",
    "FakeTarget",
    "TargetCounter",
]
