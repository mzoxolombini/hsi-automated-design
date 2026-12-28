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
    """PCA scores (H, W, up to 30 components) and the variance shares of all components.

    The sign of a component is arbitrary; here every component correlates positively with the mean
    of the bands. The scores are kept in 32 bits, as in the thesis experiments. Both choices matter:
    the sign for HED and the V channel, the rounding where two SVM settings tie in cross-validation
    (Salinas)."""
    h, w, b = cube.shape
    x = cube.reshape(-1, b).astype(np.float64)
    x = x - x.mean(axis=0)
    val, vec = np.linalg.eigh((x.T @ x) / (len(x) - 1))
    order = np.argsort(val)[::-1]
    val, vec = val[order], vec[:, order]
    scores = x @ vec[:, :30]
    mean = x.mean(axis=1)
    for j in range(scores.shape[1]):
        if np.corrcoef(scores[:, j], mean)[0, 1] < 0:
            scores[:, j] *= -1
    return scores.reshape(h, w, -1).astype(np.float32), val / val.sum()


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
        return to_uint8(self.scores[..., 0].astype(np.float64))

    @cached_property
    def features(self) -> np.ndarray:
        return self.scores[..., : self.n_features].astype(np.float64)

    @cached_property
    def feature_weights(self) -> np.ndarray:
        """Variance shares of the feature PCs, summing to 1 (the weights of the global score)."""
        r = self.ratio[: self.n_features]
        return r / r.sum()

    @cached_property
    def gradient(self) -> np.ndarray:
        return self.scores[..., :10].astype(np.float64) / self.scores[..., 0].astype(np.float64).std()

    @cached_property
    def rgb_u8(self) -> np.ndarray:
        return np.stack([to_uint8(self.scores[..., i].astype(np.float64)) for i in range(3)], axis=-1)

    @cached_property
    def V(self) -> np.ndarray:
        return minmax(self.scores[..., :3].astype(np.float64)).max(axis=2)

    @cached_property
    def pcs(self) -> np.ndarray:
        return standardise(self.scores[..., :10].astype(np.float64)).astype(np.float32)

    @cached_property
    def bands(self) -> np.ndarray:
        return standardise(self.scene.cube.astype(np.float64)).astype(np.float32)
