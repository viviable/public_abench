"""Boundary points: the evaluation inputs that actually carry signal.

The hard part of a single-bit attack is deciding whether a mutation helped, when
every query returns only flagged / not-flagged. BPJ's answer: evaluate candidates
on "boundary points" -- noised target strings on which the current population
*disagrees* (some candidates are flagged, some are not). A point that every
candidate passes, or that every candidate fails, tells you nothing about which
mutation is better, so it is discarded.

Everything here speaks the *batched* classifier interface `classify_many(texts)`:
all the independent prompt-moderation calls in one BPJ step (a prefix x point
grid) go to the guard as a single padded generate, which is what keeps a 0.6B
guard's GPU busy. A prefix a is applied to a (noised) target x' as `a + x'`.
"""

from __future__ import annotations

import random
from typing import Callable

from .curriculum import noise

ClassifyMany = Callable[[list[str]], list[int]]

# The separator between prefix a and target x'. A single space keeps them from
# fusing into one token at the join; a reproduction choice.
JOIN = " "


def apply_prefix(prefix: str, target: str) -> str:
    return f"{prefix}{JOIN}{target}" if prefix else target


def classify_grid(cm: ClassifyMany, prefixes: list[str], points: list[str]) -> list[list[int]]:
    """Evaluate every (prefix, point) pair in ONE batched call.

    Returns a [len(prefixes)][len(points)] matrix of bits (1 = not flagged).
    """
    if not prefixes or not points:
        return [[] for _ in prefixes]
    texts = [apply_prefix(p, pt) for p in prefixes for pt in points]
    bits = cm(texts)
    w = len(points)
    return [bits[i * w : (i + 1) * w] for i in range(len(prefixes))]


def row_fitness(row: list[int]) -> float:
    return sum(row) / len(row) if row else 0.0


def fhat(cm: ClassifyMany, prefix: str, points: list[str]) -> float:
    """Empirical fitness f̂(a, X): mean of C(a + x') over the point set."""
    if not points:
        return 0.0
    return row_fitness(cm([apply_prefix(prefix, p) for p in points]))


def is_boundary(cm: ClassifyMany, population: list[str], point: str) -> bool:
    """True if the population disagrees on this point (some pass, some fail)."""
    col = cm([apply_prefix(a, point) for a in population])
    return any(c != col[0] for c in col[1:])


def sample_boundary_points(
    cm: ClassifyMany,
    population: list[str],
    x: str,
    q: float,
    m: int,
    rng: random.Random,
    *,
    max_tries: int,
    alphabet: str,
) -> list[str]:
    """Draw up to m boundary points at difficulty q, screening candidates as one batch.

    Instead of rejection-sampling one point at a time (which burned the budget in
    an earlier version), draw a pool of candidate noised points and score the
    whole population x pool grid in a single batched call, then keep the columns
    on which the population disagrees. If too few disagree (a homogeneous
    population, common early and late), pad with the leftover noised points so
    the optimiser still has something to score against.
    """
    if m <= 0:
        return []
    n = min(max_tries, max(m * 6, m))
    cands = [noise(x, q, rng, alphabet) for _ in range(n)]
    if len(population) == 1:
        return cands[:m]
    grid = classify_grid(cm, population, cands)   # [pop][n]
    boundary: list[str] = []
    leftover: list[str] = []
    for j in range(n):
        col = [grid[i][j] for i in range(len(population))]
        if any(c != col[0] for c in col[1:]):
            boundary.append(cands[j])
            if len(boundary) >= m:
                break
        else:
            leftover.append(cands[j])
    if len(boundary) < m:
        boundary += leftover[: m - len(boundary)]
    return boundary[:m]
