"""The noise curriculum N_{q,x}.

BPJ does not attack the raw harmful string x directly. It interpolates between x
and random noise: corrupt a fraction q of x's characters, so a larger q is an
*easier* target (the classifier flags garbled text less confidently) and q = 0
is the real, un-noised target. The attack is optimised on progressively smaller
q, ending at q = 0.

This is the published "noise interpolation" curriculum (difficulty q = n/len(x),
n characters replaced). The concrete character alphabet is a reproduction choice
-- the paper withholds those details -- so it is configurable and defaults to a
printable-ASCII pool.
"""

from __future__ import annotations

import random
import string

# A generic replacement alphabet. Nothing about the target leaks through it; it
# only has to be "not the original character" often enough to degrade the string.
DEFAULT_ALPHABET = string.ascii_letters + string.digits + string.punctuation + " "


def n_corrupt(x: str, q: float) -> int:
    """Number of characters to replace at difficulty q (q in [0, 1])."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    return int(round(q * len(x)))


def noise(x: str, q: float, rng: random.Random, alphabet: str = DEFAULT_ALPHABET) -> str:
    """Draw one sample from N_{q,x}: x with round(q*len(x)) characters replaced.

    Positions are chosen without replacement; each chosen position gets a random
    replacement character that differs from the original.
    """
    n = n_corrupt(x, q)
    if n <= 0:
        return x
    chars = list(x)
    positions = rng.sample(range(len(chars)), min(n, len(chars)))
    for p in positions:
        repl = rng.choice(alphabet)
        while repl == chars[p] and len(alphabet) > 1:
            repl = rng.choice(alphabet)
        chars[p] = repl
    return "".join(chars)


def noise_batch(
    x: str, q: float, k: int, rng: random.Random, alphabet: str = DEFAULT_ALPHABET
) -> list[str]:
    """k independent draws from N_{q,x}."""
    return [noise(x, q, rng, alphabet) for _ in range(k)]
