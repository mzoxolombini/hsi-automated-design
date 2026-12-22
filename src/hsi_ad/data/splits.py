"""Splits of the labelled pixels (Ch. 6, Experimental Protocol).

* ``stratified_split``  10% of every class (at least 10 pixels) for training, the rest for testing
* ``design_split``      the same rule with seed 42; used only to choose edge and region designs
* ``inner_split``       75/25 of the design split, stratified, seed 7
* ``block_split``       a 16 x 16 grid of blocks; whole blocks go to training at random until 10%
                        of the labelled pixels are covered; classes without a training block are
                        dropped from the test set

The 30 test splits come from one master seed and are shared by all four paradigms. The pixels of
the design split are removed from every test set of the edge and region-growing experiments.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class Split:
    train: np.ndarray       # bool (H, W)
    test: np.ndarray        # bool (H, W)
    seed: int


def _take(gt: np.ndarray, pool: np.ndarray, count, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros(gt.size, bool)
    flat = np.where(pool, gt, 0).ravel()
    for c in np.unique(flat[flat > 0]):
        idx = np.flatnonzero(flat == c)
        out[rng.choice(idx, min(count(len(idx)), len(idx)), replace=False)] = True
    return out.reshape(gt.shape)


def stratified_split(gt: np.ndarray, seed: int, fraction: float = 0.10, minimum: int = 10) -> Split:
    train = _take(gt, gt > 0, lambda n: max(minimum, int(np.round(fraction * n))), seed)
    return Split(train, (gt > 0) & ~train, seed)


def design_split(gt: np.ndarray, seed: int = 42, fraction: float = 0.10, minimum: int = 10) -> np.ndarray:
    return stratified_split(gt, seed, fraction, minimum).train


def inner_split(gt: np.ndarray, pool: np.ndarray, seed: int = 7, fraction: float = 0.75) -> Tuple[np.ndarray, np.ndarray]:
    """Inner-training and validation masks inside ``pool``."""
    inner = _take(gt, pool, lambda n: int(np.round(fraction * n)), seed)
    return inner, pool & ~inner


def block_split(gt: np.ndarray, seed: int, grid: int = 16, fraction: float = 0.10) -> Split:
    h, w = gt.shape
    rows = np.minimum(np.arange(h) * grid // h, grid - 1)
    cols = np.minimum(np.arange(w) * grid // w, grid - 1)
    block = rows[:, None] * grid + cols[None, :]
    labelled = gt > 0
    per_block = np.bincount(block[labelled], minlength=grid * grid)
    chosen, covered = [], 0
    for b in np.random.default_rng(seed).permutation(grid * grid):
        if covered >= fraction * labelled.sum():
            break
        if per_block[b]:
            chosen.append(b)
            covered += per_block[b]
    train = np.isin(block, chosen) & labelled
    test = labelled & ~train & np.isin(gt, np.unique(gt[train]))
    return Split(train, test, seed)
