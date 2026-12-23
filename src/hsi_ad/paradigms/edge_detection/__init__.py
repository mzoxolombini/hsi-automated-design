"""Edge-based segmentation (Ch. 3 and 9): fixed HED side outputs fused with classical detectors.

The ground truth labels fields, not edges, so the fusion is learned from pairs of labelled pixels:
a pair at most 15 pixels apart is labelled 1 if its pixels belong to different classes, and is
described by the largest value of every edge map along the line between them.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from skimage.measure import label
from skimage.morphology import local_minima
from skimage.segmentation import watershed
from sklearn.linear_model import LogisticRegression

from ...regions import relabel

EPS = 1e-7


@njit(cache=True)
def _line_max(maps, a, b):
    out = np.empty((len(a), maps.shape[2]), np.float32)
    for i in range(len(a)):
        dy, dx = b[i, 0] - a[i, 0], b[i, 1] - a[i, 1]
        n = max(abs(dy), abs(dx))
        for t in range(n + 1):
            f = t / max(n, 1)
            y, x = int(np.rint(a[i, 0] + f * dy)), int(np.rint(a[i, 1] + f * dx))       # half to even
            for k in range(maps.shape[2]):
                if t == 0 or maps[y, x, k] > out[i, k]:
                    out[i, k] = maps[y, x, k]
    return out


def pairs(gt: np.ndarray, pixels: np.ndarray, distance: float = 15,
          involve: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs of ``pixels`` at most ``distance`` apart: end points a and b, and y = 1 for different
    classes. ``pixels`` is a mask or an array of flat indices, whose order decides which end of a pair
    comes first. With ``involve``, a mask, only pairs with at least one end in it, first pixel first."""
    flat = np.flatnonzero(pixels) if pixels.dtype == bool else np.asarray(pixels, np.int64)
    yx = np.stack(np.divmod(flat, gt.shape[1]), axis=1)
    ij = cKDTree(yx).query_pairs(distance, output_type="ndarray")
    if involve is not None:
        inside = involve.ravel()[flat]
        ij = ij[inside[ij[:, 0]] | inside[ij[:, 1]]]
        ij = np.where((flat[ij[:, 0]] > flat[ij[:, 1]])[:, None], ij[:, ::-1], ij)
        ij = ij[np.lexsort((flat[ij[:, 1]], flat[ij[:, 0]]))]
    else:
        ij = ij[np.lexsort((ij[:, 1], ij[:, 0]))]
    a, b = yx[ij[:, 0]], yx[ij[:, 1]]
    return a, b, (gt[a[:, 0], a[:, 1]] != gt[b[:, 0], b[:, 1]]).astype(int)


def describe(maps: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Largest value of every map on the straight line from a to b, end points included."""
    return _line_max(np.ascontiguousarray(maps, np.float32), a.astype(np.int64), b.astype(np.int64))


def fit_fusion(x: np.ndarray, y: np.ndarray, C: float = 1.0) -> LogisticRegression:
    """Class-balanced logistic regression with an L2 penalty."""
    return LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(x, y)


def edge_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Weighted binary cross-entropy on pairs, minimised."""
    p, beta = np.clip(p, EPS, 1 - EPS), y.mean()
    return float(-np.mean(y * np.log(p) / (beta + EPS) + (1 - y) * np.log(1 - p) / (1 - beta + EPS)))


def fused_map(maps: np.ndarray, model: LogisticRegression) -> np.ndarray:
    return 1 / (1 + np.exp(-(maps @ model.coef_[0] + model.intercept_[0])))


def catchment_basins(fused: np.ndarray) -> np.ndarray:
    """Regions: the 8-bit fused map flooded from its regional minima, 8-connectivity."""
    e = np.round(fused * 255).astype(np.uint8)
    marks = label(local_minima(e, connectivity=2), connectivity=2)
    if marks.max() == 0:                              # a constant map is one region
        return np.zeros(e.shape, np.int64)
    return relabel(watershed(e, marks, connectivity=2))


class EdgeMaps:
    """The five HED side outputs and all classical maps of a scene, stacked once.

    ``columns(design)`` gives the maps of a design (x0, x1, x2, x3): the side outputs are always
    present, and gene value 0 leaves a detector out.
    """

    def __init__(self, side_outputs: Sequence[np.ndarray], pc1_u8: np.ndarray, settings: Dict[str, List[Any]]):
        from .classical import detect
        maps, self.n_side, self.index = list(side_outputs), len(side_outputs), []
        for family, options in settings.items():
            start = len(maps)
            maps += [detect(family, o, pc1_u8) for o in options]
            self.index.append(start)
        self.stack = np.stack(maps, axis=-1).astype(np.float16).astype(np.float32)   # stored in 16 bits

    def columns(self, design: Sequence[int]) -> List[int]:
        return list(range(self.n_side)) + [s + v - 1 for s, v in zip(self.index, design) if v > 0]
