"""Marker-controlled watershed (Ch. 3 and 8). A design is [sigma, g, m, h, c, A]; it is applied in
five steps (smooth, gradient, markers, flood, merge) and rated by the global score."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from numba import njit
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.morphology import h_minima
from skimage.segmentation import watershed

from ..regions import relabel

_FOOTPRINT = np.ones((3, 3), bool)
PC1_OPERATORS = ("sobel_pc1", "morph_pc1")


@njit(cache=True)
def _rcmg(x):
    """Robust colour morphological gradient (Evans and Liu): the 3 x 3 pair furthest apart is
    removed; the gradient is the largest distance among the other seven vectors."""
    h, w, m = x.shape
    out = np.empty((h, w))
    ys, xs, d = np.empty(9, np.int64), np.empty(9, np.int64), np.empty((9, 9))
    for y in range(h):
        for c in range(w):
            n = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ys[n], xs[n] = min(max(y + dy, 0), h - 1), min(max(c + dx, 0), w - 1)
                    n += 1
            top, r, s = -1.0, 0, 0
            for i in range(9):
                for j in range(i + 1, 9):
                    t = 0.0
                    for b in range(m):
                        t += (x[ys[i], xs[i], b] - x[ys[j], xs[j], b]) ** 2
                    d[i, j] = t
                    if t > top:
                        top, r, s = t, i, j
            g = 0.0
            for i in range(9):
                for j in range(i + 1, 9):
                    if i != r and i != s and j != r and j != s and d[i, j] > g:
                        g = d[i, j]
            out[y, c] = np.sqrt(g)
    return out


def _sobel(x: np.ndarray) -> np.ndarray:
    return np.hypot(ndi.sobel(x, 0), ndi.sobel(x, 1))


def gradient_image(bands: np.ndarray, sigma: float, g: str, m: int) -> np.ndarray:
    """8-bit gradient image; its 99.5th percentile becomes 255."""
    n = 1 if g in PC1_OPERATORS else int(m)
    x = np.stack([ndi.gaussian_filter(bands[..., i], sigma) if sigma > 0 else bands[..., i] for i in range(n)], -1)
    if g == "sobel_pc1":
        grad = _sobel(x[..., 0])
    elif g == "morph_pc1":
        grad = ndi.grey_dilation(x[..., 0], (3, 3)) - ndi.grey_erosion(x[..., 0], (3, 3))
    elif g == "sup_sobel":
        grad = np.max([_sobel(x[..., i]) for i in range(n)], axis=0)
    elif g == "rcmg":
        grad = _rcmg(np.ascontiguousarray(x))
    else:
        raise ValueError(f"unknown gradient operator {g!r}")
    top = np.percentile(grad, 99.5)
    return np.round(np.clip(grad / (top if top > 0 else 1.0) * 255, 0, 255)).astype(np.uint8)


def markers(grad: np.ndarray, h: float) -> np.ndarray:
    """8-connected h-minima deeper than h x 255 grey levels (rounded, at least 1)."""
    return label(h_minima(grad, max(1, round(h * 255)), footprint=_FOOTPRINT), connectivity=2)


def flood(grad: np.ndarray, marks: np.ndarray, c: float, A: int) -> np.ndarray:
    """Flood from the markers, then drop regions below A pixels and flood again from the rest."""
    reg = watershed(grad, marks, connectivity=2, compactness=c)
    if A > 0:
        keep = np.bincount(reg.ravel()) >= A
        if keep[1:].any() and not keep[1:].all():
            reg = watershed(grad, np.where(keep[reg], reg, 0), connectivity=2, compactness=c)
    return relabel(reg)


def segment(bands: np.ndarray, design: Dict[str, Any]) -> np.ndarray:
    grad = gradient_image(bands, design["sigma"], design["g"], design["m"])
    return flood(grad, markers(grad, design["h"]), design["c"], design["A"])


def adjacency(regions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pairs (i < j) of regions that touch in the 8-neighbourhood."""
    n, codes = int(regions.max()) + 1, []
    for a, b in ((regions[:, :-1], regions[:, 1:]), (regions[:-1], regions[1:]),
                 (regions[:-1, :-1], regions[1:, 1:]), (regions[:-1, 1:], regions[1:, :-1])):
        k = a != b
        codes.append(np.minimum(a[k], b[k]).astype(np.int64) * n + np.maximum(a[k], b[k]))
    code = np.unique(np.concatenate(codes))
    return code // n, code % n


def global_score(regions: np.ndarray, features: np.ndarray, weights: np.ndarray) -> float:
    """Johnson and Xie's score on fixed scales, minimised: weighted variance inside the regions plus
    Moran's I between neighbours, rescaled to [0, 1]."""
    r = regions.ravel()
    area = np.bincount(r)
    n = len(area)
    i, j = adjacency(regions)
    wvar = moran = 0.0
    for b, lam in enumerate(weights):
        f = features[..., b].ravel()
        mean = np.bincount(r, f) / area
        inside = np.bincount(r, f * f) - area * mean ** 2
        wvar += lam * inside.sum() / f.size / f.var()
        d = mean - mean.mean()
        total = d @ d
        if len(i) and total > 0:
            moran += lam * n / len(i) * (d[i] * d[j]).sum() / total
        else:
            moran += lam                   # a single region: no neighbours to differ from
    return float(wvar + 0.5 * (moran + 1))


