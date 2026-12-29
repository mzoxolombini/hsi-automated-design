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


SCENES = ("indian_pines", "pavia_university", "salinas_valley", "botswana")


def threshold_seeds(master_seed: int, dataset: str, k: int, runs: int):
    """Seeds of the thresholding experiments as the thesis drew them, for one scene and K: one for the
    Taguchi DoE, ``runs`` for the ILS, ``runs`` for the GA, and 30 for the test runs."""
    scene = SCENES.index(dataset) if dataset in SCENES else len(SCENES)
    kids = np.random.SeedSequence([master_seed, scene, k]).spawn(8)

    def draw(sequence, n):
        return [int(s) for s in np.random.default_rng(sequence).integers(0, 2 ** 31 - 1, n)]

    return (draw(kids[0], 1)[0], draw(kids[2], runs), draw(kids[3], runs),
            draw(np.random.SeedSequence([777, scene, k] if master_seed == THESIS_MASTER else
                                        [777, scene, k, master_seed]), 30))


THESIS_MASTER = 20261213


def _run_sequence(master_seed: int, chapter: int, dataset: str) -> np.random.SeedSequence:
    """The thesis numbered these sequences by chapter and scene; another master seed gives other runs."""
    scene = SCENES.index(dataset) if dataset in SCENES else len(SCENES)
    return np.random.SeedSequence([chapter, scene] if master_seed == THESIS_MASTER else [chapter, scene, master_seed])


def watershed_seeds(dataset: str, runs: int, master_seed: int = THESIS_MASTER) -> List[int]:
    """Seeds of the PSO-WS runs, followed by those of the GA-WS runs."""
    return [int(s) for kid in _run_sequence(master_seed, 8, dataset).spawn(2)
            for s in np.random.default_rng(kid).integers(0, 2 ** 31 - 1, runs)]


def edge_seeds(dataset: str, runs: int, master_seed: int = THESIS_MASTER) -> List[int]:
    """Seeds of the ILS-HED runs."""
    return [int(s) for s in np.random.default_rng(_run_sequence(master_seed, 9, dataset)).integers(0, 2 ** 31 - 1, runs)]
