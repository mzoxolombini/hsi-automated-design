"""Band reduction and the image each paradigm reads (Ch. 6, Preprocessing).

PCA is fitted on all pixels of the raw cube (no labels, no band scaling). From it:

* ``pc1_u8``     PC1 on the 8-bit scale: thresholding, classical edge detectors, PSNR / MSE
* ``features``   the first PCs that explain 99% of the variance: classifier and global score
* ``gradient``   the first 10 PCs, all divided by the SD of PC1: watershed gradient images
* ``rgb_u8``     PC1-PC3, each on the 8-bit scale: HED input
* ``V``          value channel of PC1-PC3 min-max scaled to [0, 1]: baseline region growing
* ``pcs``        the first 10 PCs, standardised: LLM designs
* ``bands``      all bands, standardised: region mean spectra
"""
from __future__ import annotations

from functools import cached_property
from typing import Tuple

import numpy as np


def pca(cube: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Full PCA. Returns scores (H, W, B) and explained-variance shares. The sign of a component is
    arbitrary; here the loadings of every component sum to a positive number. The sign matters for
    HED and the V channel, and this convention reproduces the edge losses of Ch. 9."""
    h, w, b = cube.shape
    x = cube.reshape(-1, b).astype(np.float64)
    x = x - x.mean(axis=0)
    val, vec = np.linalg.eigh(np.cov(x.T))
    order = np.argsort(-val)
    val, vec = np.maximum(val[order], 0), vec[:, order]
    vec = vec * np.where(vec.sum(axis=0) < 0, -1.0, 1.0)
    return (x @ vec).reshape(h, w, b), val / val.sum()


def to_uint8(img: np.ndarray) -> np.ndarray:
    lo, hi = float(img.min()), float(img.max())
    return np.round(255 * (img - lo) / (hi - lo if hi > lo else 1.0)).astype(np.uint8)


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(axis=(0, 1)), x.max(axis=(0, 1))
    return (x - lo) / np.where(hi > lo, hi - lo, 1.0)


def standardise(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=(0, 1))
    return (x - x.mean(axis=(0, 1))) / np.where(sd > 0, sd, 1.0)


class Prepared:
    """A scene with every derived image, computed once and on demand."""

    def __init__(self, scene, variance: float = 0.99):
        self.scene, self.name, self.gt = scene, scene.name, scene.gt
        self.scores, self.ratio = pca(scene.cube)
        self.n_features = int(np.searchsorted(np.cumsum(self.ratio), variance) + 1)

    @cached_property
    def pc1_u8(self) -> np.ndarray:
        return to_uint8(self.scores[..., 0])

    @cached_property
    def features(self) -> np.ndarray:
        return self.scores[..., : self.n_features]

    @cached_property
    def feature_weights(self) -> np.ndarray:
        """Variance shares of the feature PCs, summing to 1 (the weights of the global score)."""
        r = self.ratio[: self.n_features]
        return r / r.sum()

    @cached_property
    def gradient(self) -> np.ndarray:
        return self.scores[..., :10] / self.scores[..., 0].std()

    @cached_property
    def rgb_u8(self) -> np.ndarray:
        return np.stack([to_uint8(self.scores[..., i]) for i in range(3)], axis=-1)

    @cached_property
    def V(self) -> np.ndarray:
        return minmax(self.scores[..., :3]).max(axis=2)

    @cached_property
    def pcs(self) -> np.ndarray:
        return standardise(self.scores[..., :10])

    @cached_property
    def bands(self) -> np.ndarray:
        return standardise(self.scene.cube.astype(np.float64))
