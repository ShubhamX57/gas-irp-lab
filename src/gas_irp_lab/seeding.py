"""One place to control randomness.

Every random choice in this project goes through a numpy Generator.
We never use the global random state. This means that the same seed
always gives the same instance, the same solver run and the same
simulation. That is what makes the experiments reproducible.
"""

from __future__ import annotations

import random

import numpy as np

DEFAULT_SEED = 42


def make_rng(seed: int | None = None) -> np.random.Generator:
    """Return a numpy Generator. If seed is None we use DEFAULT_SEED."""
    return np.random.default_rng(DEFAULT_SEED if seed is None else seed)


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Seed Python's and numpy's global generators.

    Our own code does not use global state, but some libraries might.
    Scripts call this once at the start, just to be safe.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy API kept only for third party code


def spawn_seeds(seed: int, n: int) -> list[int]:
    """Make n independent child seeds from one parent seed.

    Used when an experiment needs many runs (for example 20 seeds per
    method). The child seeds are fixed for a given parent seed.
    """
    ss = np.random.SeedSequence(seed)
    return [int(child.generate_state(1)[0]) for child in ss.spawn(n)]
