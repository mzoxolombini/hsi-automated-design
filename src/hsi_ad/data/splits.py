"""Splits of the labelled pixels (Ch. 6, Experimental Protocol).

* ``stratified_split``  10% of every class (at least 10 pixels) for training, the rest for testing
* ``design_split``      the same rule with seed 42; used only to choose edge and region designs
* ``inner_split``       75/25 of the design split, stratified, seed 7
* ``block_split``       a 16 x 16 grid of blocks; whole blocks go to training at random until 10%
                        of the labelled pixels are covered; classes without a training block are
                        dropped from the test set

The draws repeat those of the thesis experiments: every class is shuffled and its first pixels are
taken, and block draw k uses seed 1000 + k.

The 30 test splits come from one master seed and are shared by all four paradigms. The pixels of
the design split are removed from every test set of the edge and region-growing experiments.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class Split:
    train: np.ndarray       # bool (H, W)
    test: np.ndarray        # bool (H, W)
    seed: int
    order: Optional[np.ndarray] = None      # flat indices of the training pixels in the order drawn
    test_order: Optional[np.ndarray] = None # the same for the test pixels


def _draw(gt: np.ndarray, pool: np.ndarray, count, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Flat indices of the pixels taken from ``pool`` (flat indices) and of those left, class by class,
    in the order drawn."""
    rng, y, taken, left = np.random.default_rng(seed), gt.ravel()[pool], [], []
    for c in np.unique(y):
        idx = rng.permutation(pool[y == c])
        n = len(idx)
        m = min(max(count(n), 1), n - 1) if n > 1 else n     # at least one on either side
        taken.append(idx[:m])
        left.append(idx[m:])
    return np.concatenate(taken), np.concatenate(left)


def _mask(gt: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.zeros(gt.size, bool)
    out[idx] = True
    return out.reshape(gt.shape)


def _training(gt, seed, fraction, minimum) -> Tuple[np.ndarray, np.ndarray]:
    return _draw(gt, np.flatnonzero(gt > 0), lambda n: max(minimum, int(round(fraction * n))), seed)


def stratified_split(gt: np.ndarray, seed: int, fraction: float = 0.10, minimum: int = 10) -> Split:
    order, rest = _training(gt, seed, fraction, minimum)
    train = _mask(gt, order)
    return Split(train, (gt > 0) & ~train, seed, order, rest)


def design_split(gt: np.ndarray, seed: int = 42, fraction: float = 0.10, minimum: int = 10) -> np.ndarray:
    return stratified_split(gt, seed, fraction, minimum).train


def inner_split(gt: np.ndarray, pool: np.ndarray, seed: int = 7, fraction: float = 0.75,
                design_seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Inner-training and validation masks inside ``pool``; see ``inner_order``."""
    inner, val = inner_order(gt, pool, seed, fraction, design_seed)
    return _mask(gt, inner), _mask(gt, val)


def inner_order(gt: np.ndarray, pool: np.ndarray, seed: int = 7, fraction: float = 0.75,
                design_seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Flat indices of the inner-training and validation pixels, in the order drawn.

    The thesis shuffled the design pixels in the order in which the design split had drawn them, so
    that order is rebuilt here. A pool that is not that design split is taken in raster order."""
    order = _training(gt, design_seed, 0.10, 10)[0]
    if not np.array_equal(_mask(gt, order), pool):
        order = np.flatnonzero(pool)
    return _draw(gt, order, lambda n: int(round(fraction * n)), seed)


def block_split(gt: np.ndarray, seed: int, grid: int = 16, fraction: float = 0.10) -> Split:
    h, w = gt.shape
    rows = np.minimum(np.arange(h) * grid // h, grid - 1)
    cols = np.minimum(np.arange(w) * grid // w, grid - 1)
    block = rows[:, None] * grid + cols[None, :]
    labelled = gt > 0
    per_block = np.bincount(block[labelled], minlength=grid * grid)
    chosen, covered = [], 0
    for b in np.random.default_rng(1000 + seed).permutation(grid * grid):
        if covered >= fraction * labelled.sum():
            break
        if per_block[b]:
            chosen.append(b)
            covered += per_block[b]
    train = np.isin(block, chosen) & labelled
    test = labelled & ~train & np.isin(gt, np.unique(gt[train]))
    return Split(train, test, seed)
