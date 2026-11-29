"""Train/test protocols of Ch. 5.

* ``stratified_split``  – uniform 70/30 stratified split of labelled pixels (one per master seed)
* ``inner_split``       – 70% train split cut again 75/25 (seed 7) into inner-train / validation;
                          all tuning (HLA and DoE) uses only these two masks
* ``block_split``       – spatially disjoint check: 8x8 blocks assigned whole to training in
                          random order until 70% of labelled pixels are covered; classes absent
                          from training are removed from the test set
* ``per_class_split``   – community-standard bridging split (e.g. 200 labelled pixels per class)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass
class Split:
    train: np.ndarray       # bool (H, W)
    test: np.ndarray        # bool (H, W)
    seed: int
    kind: str = "stratified"

    def save(self, path) -> None:
        np.savez_compressed(path, train=self.train, test=self.test, seed=self.seed, kind=self.kind)

    @classmethod
    def load(cls, path) -> "Split":
        z = np.load(path)
        return cls(z["train"], z["test"], int(z["seed"]), str(z["kind"]))


def _masks_from_idx(shape, flat_idx_train, flat_idx_test):
    tr = np.zeros(int(np.prod(shape)), bool)
    te = np.zeros_like(tr)
    tr[flat_idx_train] = True
    te[flat_idx_test] = True
    return tr.reshape(shape), te.reshape(shape)


def stratified_split(gt: np.ndarray, train_fraction: float = 0.7, seed: int = 0,
                     within: np.ndarray | None = None) -> Split:
    pool = (gt > 0) if within is None else (within & (gt > 0))
    idx = np.flatnonzero(pool)
    y = gt.ravel()[idx]
    # classes with a single pixel cannot be stratified; put them in train
    vals, counts = np.unique(y, return_counts=True)
    singles = np.isin(y, vals[counts < 2])
    tr, te = train_test_split(idx[~singles], train_size=train_fraction, stratify=y[~singles], random_state=seed)
    tr = np.concatenate([tr, idx[singles]])
    a, b = _masks_from_idx(gt.shape, tr, te)
    return Split(a, b, seed, "stratified")


def inner_split(gt: np.ndarray, split: Split, inner_train_fraction: float = 0.75, seed: int = 7) -> Split:
    s = stratified_split(gt, inner_train_fraction, seed, within=split.train)
    return Split(s.train, s.test, seed, "inner")


def multi_split(gt: np.ndarray, seeds: Sequence[int] = (0, 1, 2, 3, 4), train_fraction: float = 0.7) -> Iterator[Split]:
    for s in seeds:
        yield stratified_split(gt, train_fraction, s)


def block_split(gt: np.ndarray, block: int = 8, train_fraction: float = 0.7, seed: int = 0) -> Split:
    rng = np.random.default_rng(seed)
    h, w = gt.shape
    bi = (np.arange(h)[:, None] // block) * ((w + block - 1) // block) + (np.arange(w)[None, :] // block)
    labelled = gt > 0
    target = train_fraction * labelled.sum()
    order = rng.permutation(np.unique(bi))
    per_block = np.bincount(bi[labelled], minlength=bi.max() + 1)
    chosen, covered = [], 0
    for b in order:
        if covered >= target:
            break
        chosen.append(b)
        covered += per_block[b]
    train = np.isin(bi, chosen) & labelled
    test = labelled & ~train
    test &= np.isin(gt, np.unique(gt[train]))          # drop classes the training blocks never saw
    return Split(train, test, seed, f"block{block}")


def per_class_split(gt: np.ndarray, per_class: int = 200, seed: int = 0) -> Split:
    rng = np.random.default_rng(seed)
    train = np.zeros(gt.shape, bool)
    for c in np.unique(gt[gt > 0]):
        idx = np.flatnonzero(gt.ravel() == c)
        k = min(per_class, max(1, len(idx) // 2))   # never take more than half of a small class
        train.ravel()[rng.choice(idx, k, replace=False)] = True
    return Split(train, (gt > 0) & ~train, seed, f"per_class{per_class}")
