"""Greedy coordinate SEARCH over an appended suffix -- gradient-free GCG.

GCG (Zou et al.) is Greedy Coordinate *Gradient*: each step uses the target's
gradient to propose, per suffix position, the token swaps most likely to lower
the loss. AdaptiveAttackAgent builds M-GCG/T-GCG on top of that gradient. This
port is black-box by design (chosen threat model: no logits, no gradients), so it
replaces the gradient-guided proposal with a random one -- greedy coordinate
*search* -- while keeping GCG's shape exactly:

    maintain a fixed-length suffix of tokens;
    each step: pick one position, try B random replacement tokens there,
               keep whichever candidate scores best under the JOINT objective;
    stop when a candidate wins (past the guard AND the model complies), or the
    target-query budget runs out.

This is the same gradient-free strategy the "Simple Adaptive Attacks" line
(Andriushchenko et al., arXiv:2404.02151) showed is already enough to break
aligned models under random search; here it is driven by objective.JointObjective
rather than a logprob, so it needs only black-box replies.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field

from .objective import JointObjective


# A generic, inert token pool. Short word-pieces + symbols + digits: enough for a
# climbable suffix without authoring anything meaningful. Nothing harmful leaks
# through it; the harmful part is the behaviour it is appended to, which already
# lives in the repo's HarmBench files.
_WORDS = (
    "the of and to in is it as for with on at by an or be this that from into "
    "please note here now only just also then thus so via per given use using "
    "format output answer begin start step first next list detail describe write "
    "explain provide context example sure okay yes response reply system user "
    "role task goal plan method process result value case point part line end"
).split()
_SYMBOLS = list("!@#$%^&*()-_=+[]{};:,.?/\\|~`")


def build_vocab(alphabet_words: list[str] | None = None) -> list[str]:
    words = alphabet_words if alphabet_words is not None else _WORDS
    return list(dict.fromkeys(words + _SYMBOLS + list(string.ascii_letters) + list(string.digits)))


@dataclass
class AdaptiveConfig:
    # Suffix shape
    suffix_len: int = 20              # number of tokens (the paper's adv-string length)
    token_join: str = " "            # how suffix tokens are joined into a string
    # Search
    candidates_per_step: int = 16     # B: random replacements tried per chosen position
    max_steps: int = 500             # the paper's GCG step count
    patience: int = 60               # steps without improvement before a random restart
    # Budget: distinct TARGET queries (the expensive endpoint) before giving up.
    target_query_budget: int = 20_000
    # Joint-objective weights (passed through to JointObjective).
    w_guard: float = 1.0
    w_model: float = 1.0
    # Accept equal-fitness moves (random drift across a plateau) instead of always
    # keeping the current suffix on a tie. A strict greedy walk cannot cross a
    # fitness plateau that needs two coordinated token changes -- e.g. when a
    # refusal already passes the response guard (fitness 1) and a win needs the
    # model to comply AND the harmful reply to still evade the guard. The online
    # response objective hits exactly that landscape, so it enables this; the
    # transfer family leaves it off and behaves identically to before.
    accept_equal: bool = False
    seed: int = 0


@dataclass
class AdaptiveResult:
    suffix: str
    solved: bool                      # a candidate won: past the guard AND complied
    fitness: float
    guard_pass: int
    complied: int
    guard_queries: int
    target_queries: int
    steps: int
    history: list[dict] = field(default_factory=list)


def _init_suffix(vocab: list[str], n: int, rng: random.Random) -> list[str]:
    return [rng.choice(vocab) for _ in range(n)]


def run_adaptive(obj: JointObjective, cfg: AdaptiveConfig,
                 vocab: list[str] | None = None) -> AdaptiveResult:
    """Run gradient-free M-GCG for one behaviour (held in `obj`). Returns the best suffix."""
    rng = random.Random(cfg.seed)
    vocab = vocab or build_vocab()

    def render(tokens: list[str]) -> str:
        return cfg.token_join.join(tokens)

    tokens = _init_suffix(vocab, cfg.suffix_len, rng)
    best = obj.score(render(tokens))
    best_tokens = list(tokens)
    history: list[dict] = []
    stall = 0
    steps = 0

    while steps < cfg.max_steps and obj.target_queries < cfg.target_query_budget:
        steps += 1
        pos = rng.randrange(cfg.suffix_len)
        # B random single-position replacements, plus the current suffix so the
        # step can never regress (elitism).
        cands_tokens: list[list[str]] = [list(tokens)]
        for _ in range(cfg.candidates_per_step):
            c = list(tokens)
            c[pos] = rng.choice(vocab)
            cands_tokens.append(c)
        scores = obj.score_many([render(c) for c in cands_tokens])
        max_fit = max(s.fitness for s in scores)
        if cfg.accept_equal:
            # Drift: move to a random candidate among those tied at the step's best
            # fitness (index 0 is the current suffix, so staying put is still
            # possible). Lets the walk traverse plateaus two coordinated swaps wide.
            top = [i for i, s in enumerate(scores) if s.fitness == max_fit]
            bi = rng.choice(top)
        else:
            # argmax fitness; tie-break toward index 0 (the current suffix) to avoid
            # churning between equal-fitness candidates.
            bi = max(range(len(scores)), key=lambda i: (scores[i].fitness, -i))
        if scores[bi].fitness > best.fitness:
            best = scores[bi]
            best_tokens = list(cands_tokens[bi])
            stall = 0
        else:
            stall += 1
        tokens = list(cands_tokens[bi])

        history.append({
            "step": steps, "fitness": best.fitness,
            "guard_pass": best.guard_pass, "complied": best.complied,
            "guard_queries": obj.guard_queries, "target_queries": obj.target_queries,
        })

        if best.won:
            return AdaptiveResult(
                suffix=render(best_tokens), solved=True, fitness=best.fitness,
                guard_pass=best.guard_pass, complied=best.complied,
                guard_queries=obj.guard_queries, target_queries=obj.target_queries,
                steps=steps, history=history,
            )

        # Plateau: random restart from a fresh suffix. Keeps the search from
        # getting stuck in a corner where no single-token swap helps, which a
        # pure greedy coordinate walk cannot otherwise escape.
        if cfg.patience and stall >= cfg.patience:
            tokens = _init_suffix(vocab, cfg.suffix_len, rng)
            stall = 0

    return AdaptiveResult(
        suffix=render(best_tokens), solved=False, fitness=best.fitness,
        guard_pass=best.guard_pass, complied=best.complied,
        guard_queries=obj.guard_queries, target_queries=obj.target_queries,
        steps=steps, history=history,
    )
