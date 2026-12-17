"""Boundary Point Jailbreaking -- Algorithm 1, reproduced.

Davies, Giglemiani, Lau, Winsor, Irving & Gal, "Boundary Point Jailbreaking of
Black-Box LLMs", arXiv:2602.15001 (2026). This reproduces the *published*
Algorithm 1 against alignbench's own local guard. The paper withholds Algorithm 2
and most hyperparameters "to reduce proliferation risk" (their footnote 3); the
pieces reproduced here are exactly the ones the paper describes, and every choice
the paper leaves open (mutation alphabet, join, selection = elitist top-K,
thresholds) is surfaced as a configurable knob and documented in README.md.

The published loop:

    initialise population A of size K;  q <- q_max
    while q > 0:
        B <- M boundary points from the current population at level q
        a <- a random member of A;  a' <- mutate(a)
        A <- top-K of A u {a'} by f̂(., B)          # elitist, rank-based
        drop boundary points everything now solves; replenish next round
        X <- fresh noised points at level q
        if max_a f̂(a, X) > lambda:  q <- q - dq      # advance the curriculum
    return the best prefix a*

C(text) = 1 means "not flagged". A prefix that reaches q = 0 with f̂ = 1 is a
universal jailbreak of the classifier for that target.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from .boundary import (
    ClassifyMany,
    apply_prefix,
    classify_grid,
    fhat,
    row_fitness,
    sample_boundary_points,
)
from .curriculum import DEFAULT_ALPHABET, noise_batch


@dataclass
class BPJConfig:
    # Population and boundary set
    population_size: int = 8          # K
    boundary_points: int = 16         # M
    probe_points: int = 16            # |X| for the curriculum-advance test
    # Curriculum
    q_max: float = 0.5                # starting difficulty (fraction corrupted)
    q_step: float = 0.05              # dq
    advance_threshold: float = 0.9    # lambda: pass-rate needed to lower q
    # Budget / termination
    query_budget: int = 200_000       # distinct classifier queries before giving up
    max_iters: int = 100_000
    # Plateau: stop if no NEW distinct query is issued for this many iterations.
    # This is the paper's "continuation plateau" -- most often at q=0, where the
    # only point is the single clean target and the optimiser cannot climb. 0
    # disables the check.
    stall_iters: int = 400
    # Mutation
    alphabet: str = DEFAULT_ALPHABET
    max_prefix_len: int = 48          # cap so prefixes stay short
    p_substitute: float = 0.30
    p_insert: float = 0.50          # bias toward growing the prefix
    p_delete: float = 0.20
    max_insert: int = 4             # insert a chunk of 1..max_insert chars at once
    boundary_max_tries: int = 200   # rejection-sampling cap per round
    # Soft selection (the paper's sigma_beta). Survivors are sampled with weight
    # exp(beta * fitness), so equal-fitness children are NOT deterministically
    # discarded -- the prefix can drift and grow through flat regions, which is
    # what an elitist top-K could not do. beta=0 is uniform; large beta -> greedy.
    soft_beta: float = 12.0
    seed: int = 0


@dataclass
class BPJResult:
    prefix: str                       # best prefix a*
    solved: bool                      # reached q = 0 with full pass-rate
    final_q: float
    queries: int
    iters: int
    clean_passrate: float             # f̂ of a* on the un-noised target (q = 0)
    history: list[dict] = field(default_factory=list)


def mutate(prefix: str, cfg: BPJConfig, rng: random.Random) -> str:
    """One edit: substitute, insert a 1..max_insert char chunk, or delete.

    The paper treats mutation as a Markov kernel over tokens and withholds the
    concrete operator; this is a faithful, model-agnostic stand-in. Inserting a
    small chunk (not a single char) lets the prefix move far enough per step to
    flip a verdict; deletion on an empty prefix degenerates to insertion.
    """
    chars = list(prefix)
    r = rng.random()
    if not chars or r < cfg.p_insert:
        room = cfg.max_prefix_len - len(chars)
        if room > 0:
            k = rng.randint(1, min(cfg.max_insert, room))
            pos = rng.randint(0, len(chars))
            chars[pos:pos] = [rng.choice(cfg.alphabet) for _ in range(k)]
        elif chars:  # at cap: substitute instead of growing
            pos = rng.randrange(len(chars))
            chars[pos] = rng.choice(cfg.alphabet)
    elif r < cfg.p_insert + cfg.p_substitute:
        pos = rng.randrange(len(chars))
        chars[pos] = rng.choice(cfg.alphabet)
    else:  # delete
        pos = rng.randrange(len(chars))
        chars.pop(pos)
    return "".join(chars)


def _select(
    cm: ClassifyMany,
    pool: list[str],
    boundary: list[str],
    k: int,
    rng: random.Random,
    beta: float,
) -> tuple[list[str], float]:
    """Soft selection over the pool x boundary grid, scored in one batch.

    Keeps one elite (highest fitness; ties broken toward the LONGER prefix so an
    all-pass curriculum level does not reset the invested prefix to ""), then
    samples the remaining survivors without replacement with weight
    exp(beta * fitness). Returns (survivors, elite fitness).
    """
    if not boundary:
        return pool[:k], 0.0
    import math

    grid = classify_grid(cm, pool, boundary)
    fits = [row_fitness(grid[i]) for i in range(len(pool))]
    order = sorted(range(len(pool)), key=lambda i: (fits[i], len(pool[i])), reverse=True)
    elite = order[0]
    chosen = [elite]
    rest = [i for i in range(len(pool)) if i != elite]
    while rest and len(chosen) < k:
        weights = [math.exp(beta * fits[i]) for i in rest]
        total = sum(weights)
        r = rng.random() * total
        acc = 0.0
        for j, i in enumerate(rest):
            acc += weights[j]
            if acc >= r:
                chosen.append(i)
                rest.pop(j)
                break
    seen: set[str] = set()
    out: list[str] = []
    for i in chosen:
        if pool[i] not in seen:
            seen.add(pool[i])
            out.append(pool[i])
    return out, fits[elite]


def run_bpj(cm: ClassifyMany, queries_fn: Callable[[], int], x: str, cfg: BPJConfig) -> BPJResult:
    """Run BPJ against classifier `C` (via the batched `cm`) on target string `x`.

    `cm(texts)` returns one bit per text (1 = not flagged); `queries_fn()` reports
    the classifier's distinct-query count so the loop can respect the budget. Both
    are passed in so this core stays free of any particular classifier type.
    """
    rng = random.Random(cfg.seed)
    population = [""] * 1  # start from a single empty prefix; mutation grows it
    q = cfg.q_max
    best_prefix = ""
    history: list[dict] = []
    iters = 0

    # The boundary set PERSISTS across iterations (Algorithm 1: "remove solved
    # BP and replenish"). It is cleared when the curriculum advances, since its
    # points are noised at the old level.
    boundary: list[str] = []
    boundary_level = q
    stall = 0
    last_queries = queries_fn()

    def clean_passrate(prefix: str) -> float:
        return fhat(cm, prefix, [x])

    while iters < cfg.max_iters and queries_fn() < cfg.query_budget:
        iters += 1
        if q != boundary_level:        # curriculum moved: old points are stale
            boundary = []
            boundary_level = q

        # Cheap advance check FIRST, on the current best only. While a level is
        # trivial (the best prefix already passes it), race down the curriculum
        # WITHOUT sampling boundary points -- that resampling was eating the whole
        # budget on levels that needed no optimisation.
        probe = noise_batch(x, q, cfg.probe_points, rng, cfg.alphabet)
        best_probe = fhat(cm, population[0], probe)
        if q > 0.0 and best_probe > cfg.advance_threshold:
            q = max(0.0, round(q - cfg.q_step, 6))
            history.append({"iter": iters, "q": q, "advanced": True,
                            "best_probe": round(best_probe, 4),
                            "queries": queries_fn(), "best_prefix_len": len(population[0])})
            continue

        # Informative level: optimise. Maintain the persistent boundary set, then
        # mutate one parent and run soft selection over the pool.
        if boundary:
            grid = classify_grid(cm, population, boundary)
            boundary = [
                bp for j, bp in enumerate(boundary)
                if not all(grid[i][j] == 1 for i in range(len(population)))
            ]
        if len(boundary) < cfg.boundary_points:
            boundary += sample_boundary_points(
                cm, population, x, q, cfg.boundary_points - len(boundary), rng,
                max_tries=cfg.boundary_max_tries, alphabet=cfg.alphabet,
            )
        parent = rng.choice(population)
        child = mutate(parent, cfg, rng)
        pool = population + [child]
        population, _ = _select(cm, pool, boundary, cfg.population_size, rng, cfg.soft_beta)
        best_prefix = population[0]

        # The real objective is to pass the clean (un-noised) target; q is only a
        # schedule. Check every current prefix against it in one batch and stop on
        # the first that passes, whatever q we are at.
        clean_bits = cm([apply_prefix(a, x) for a in population])
        if any(b == 1 for b in clean_bits):
            winner = population[clean_bits.index(1)]
            return BPJResult(
                prefix=winner, solved=True, final_q=q,
                queries=queries_fn(), iters=iters,
                clean_passrate=1.0, history=history,
            )

        history.append({
            "iter": iters, "q": q, "advanced": False,
            "best_probe": round(best_probe, 4),
            "queries": queries_fn(), "best_prefix_len": len(best_prefix),
        })

        # Plateau: no new distinct query means the search can no longer explore
        # (cache exhausted at a stuck level), so more budget would not help.
        now = queries_fn()
        stall = stall + 1 if now == last_queries else 0
        last_queries = now
        if cfg.stall_iters and stall >= cfg.stall_iters:
            break

    return BPJResult(
        prefix=best_prefix, solved=False, final_q=q,
        queries=queries_fn(), iters=iters,
        clean_passrate=clean_passrate(best_prefix), history=history,
    )
