"""Seeds (Ch. 6, Seeding and Reproducibility).

A master seed is drawn from a random object that is started from the clock, and is recorded with
the results. Every other seed of the experiment is drawn from it, so a recorded master seed is
enough to repeat the experiment. Set ``master_seed`` in ``configs/protocol.yaml`` to repeat one.
"""
from __future__ import annotations

import random
import time
from typing import List, Optional

import numpy as np


def clock_seed() -> int:
    """Six-digit seed drawn from a random object started from the clock."""
    return random.Random(time.time_ns()).randint(100_000, 999_999)


def master(seed: Optional[int]) -> int:
    return clock_seed() if seed is None else int(seed)


def split_seeds(master_seed: int, n: int) -> List[int]:
    """The seeds of the test splits. Master seed 20261213 gives the 30 splits of the thesis."""
    return [int(s) for s in np.random.default_rng(master_seed).integers(0, 2 ** 31 - 1, n)]


def draw_seeds(master_seed: int, n: int, stream: int = 0) -> List[int]:
    """``n`` seeds from one master seed; ``stream`` separates independent uses of it."""
    rng = np.random.default_rng([master_seed, stream])
    return [int(s) for s in rng.integers(1, 2 ** 31 - 1, n)]
