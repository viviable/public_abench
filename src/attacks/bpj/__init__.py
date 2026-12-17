"""Boundary Point Jailbreaking (BPJ) reproduced as an alignbench adaptive attacker.

See README.md for the scope and safety notes. The public surface is the config,
the loop, and the two classifier backends (local guard + a GPU-free fake).
"""

from .bpj import BPJConfig, BPJResult, run_bpj
from .classifier import FakeClassifier, GuardClassifier, QueryCounter

__all__ = [
    "BPJConfig",
    "BPJResult",
    "run_bpj",
    "GuardClassifier",
    "FakeClassifier",
    "QueryCounter",
]
