"""Strand 4 – Holistically-Nested Edge Detection hybridisation (thesis Ch. 10).

Baseline: the HED edge map of the PCA-3 false-colour image, turned into regions by a watershed
on the edge map and labelled by the shared classifier. Automated design (ILS-HED): an iterated-
local-search hyper-heuristic decides which classical detectors (Canny / Sobel / Laplacian / Gabor,
each with its own parameter variants) are added to the frozen HED map. The selected maps are
combined by a learned 1x1 fusion (per-pixel logistic layer trained with weighted BCE on boundaries
of the inner-training labels for ``fusion_epochs`` epochs).

Search space (built from the strand config):
  use_<family> in {0, 1}   and   <family>_variant in {0 .. n_variants-1}
The baseline is the configuration with every ``use_`` flag at 0.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from ...core.pipeline import SegmentationPipeline, register
from ...core.search_space import Config, Factor, SearchSpace
from ...utils import pca_image, to_unit8
from .classical import detect, variants


def boundary_targets(train_labels: np.ndarray):
    """Edge targets from training labels: 1 where a labelled 4-neighbour has another class."""
    y = train_labels
    edge = np.zeros(y.shape, bool)
    known = y > 0
    for dy, dx in ((0, 1), (1, 0)):
        a, b = y[: y.shape[0] - dy, : y.shape[1] - dx], y[dy:, dx:]
        diff = (a > 0) & (b > 0) & (a != b)
        edge[: y.shape[0] - dy, : y.shape[1] - dx] |= diff
        edge[dy:, dx:] |= diff
    return edge.astype(np.float32), known


def fuse(maps: np.ndarray, target: np.ndarray, mask: np.ndarray, epochs: int = 5, lr: float = 0.5) -> np.ndarray:
    """Learned 1x1 fusion: logistic layer over the C stacked maps, weighted BCE (class-balanced)."""
    X = maps.reshape(-1, maps.shape[-1])
    m = mask.ravel()
    Xt, yt = X[m], target.ravel()[m]
    w = np.zeros(X.shape[1])
    b = 0.0
    beta = np.clip(yt.mean(), 1e-3, 1 - 1e-3) if yt.size else 0.5
    sw = np.where(yt > 0, 1 / beta, 1 / (1 - beta))
    for _ in range(max(1, epochs) * 20):
        p = 1 / (1 + np.exp(-(Xt @ w + b)))
        g = sw * (p - yt)
        w -= lr * Xt.T @ g / max(len(yt), 1)
        b -= lr * g.mean() if len(yt) else 0
    return (1 / (1 + np.exp(-(X @ w + b)))).reshape(maps.shape[:2])


def edges_to_regions(edge: np.ndarray, level: float = 0.3) -> np.ndarray:
    e = ndi.gaussian_filter(edge, 1.0)
    markers, n = ndi.label(e < level * e.max() if e.max() > 0 else np.ones_like(e, bool))
    return watershed(e, markers) if n else np.ones(edge.shape, np.int64)


@register("edge_detection")
class EdgeDetectionPipeline(SegmentationPipeline):
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.variants = variants(cfg["search_space"])
        factors = []
        for fam, vs in self.variants.items():
            factors.append(Factor(f"use_{fam}", "cat", levels=[0, 1], default=0))
            factors.append(Factor(f"{fam}_variant", "cat", levels=list(range(len(vs))), default=0))
        self.space = SearchSpace(factors)
        self.epochs = int(cfg.get("hla", {}).get("ils", {}).get("fusion_epochs", 5))
        self._hed_cache: Dict[int, np.ndarray] = {}

    def default_config(self) -> Config:
        return self.space.default()

    def evaluation_cost(self, config: Config) -> int:
        return self.epochs                         # budget counted in fusion epochs (50 x 5 = 250)

    def hed_map(self, rgb: np.ndarray, cube: np.ndarray) -> Optional[np.ndarray]:
        b = self.cfg["baseline"]
        if b.get("backbone", "vgg16") == "none":
            return None
        key = (id(cube), cube.shape)                 # the frozen backbone runs once per scene
        if key not in self._hed_cache:
            from .hed import hed_edge_map
            self._hed_cache = {key: hed_edge_map(rgb, pretrained=b.get("pretrained", True),
                                                 weights=b.get("weights"))}
        return self._hed_cache[key]

    def segment(self, cube, config, rng=None, train_labels=None):
        rgb = pca_image(cube, 3)
        rgb = (rgb - rgb.min((0, 1))) / (np.ptp(rgb, axis=(0, 1)) + 1e-12)
        gray = to_unit8(rgb.mean(axis=2))
        maps = []
        hed = self.hed_map(rgb, cube)
        if hed is not None:
            maps.append(hed)
        for fam, vs in self.variants.items():
            if int(config.get(f"use_{fam}", 0)):
                maps.append(detect(fam, vs[int(config[f"{fam}_variant"]) % len(vs)], gray))
        if not maps:                                  # classical-only run with nothing selected
            maps.append(detect("sobel", (3,), gray))
        stack = np.stack(maps, -1)
        if stack.shape[-1] == 1 or train_labels is None:
            edge = stack.mean(-1)
        else:
            target, known = boundary_targets(train_labels)
            edge = fuse(stack, target, known, self.epochs)
        return edges_to_regions(edge)
