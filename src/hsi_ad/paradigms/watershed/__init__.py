"""Strand 3 – marker-controlled watershed (thesis Ch. 9).

Pipeline: PCA (n_pca) -> Gaussian smoothing (sigma) -> Sobel gradient magnitude -> markers where
the gradient is below tau_grad x Otsu(gradient) -> watershed -> merge regions smaller than s_min
-> region labelling by the chosen classifier (svm / rf / knn).

HLA: the PSO benchmark searches tau_grad only (other factors fixed at defaults); WS-GA searches
all five factors jointly. Fitness = 0.55 OA + 0.45 AA - coverage penalty - fragmentation penalty,
computed on the validation pixels only.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import sobel, threshold_otsu
from skimage.segmentation import watershed

from ...core.pipeline import SegmentationPipeline, register
from ...core.search_space import Config, SearchSpace
from ...utils import pca_image


def merge_small(regions: np.ndarray, s_min: int) -> np.ndarray:
    """Relabel regions smaller than s_min with their most common neighbouring region."""
    if s_min <= 1:
        return regions
    out = regions.copy()
    sizes = np.bincount(out.ravel())
    for r in np.flatnonzero((sizes > 0) & (sizes < s_min)):
        m = out == r
        ring = ndi.binary_dilation(m) & ~m
        nb = out[ring]
        nb = nb[nb != r]
        if nb.size:
            out[m] = np.bincount(nb).argmax()
    _, out = np.unique(out, return_inverse=True)
    return out.reshape(regions.shape) + 1


@register("watershed")
class WatershedPipeline(SegmentationPipeline):
    def segment(self, cube, config, rng=None, train_labels=None):
        n = int(config["n_pca"])
        pcs = pca_image(cube, n)
        pcs = (pcs - pcs.mean((0, 1))) / (pcs.std((0, 1)) + 1e-12)
        smooth = np.stack([ndi.gaussian_filter(pcs[..., i], float(config["sigma"])) for i in range(n)], -1)
        grad = np.sqrt(sum(sobel(smooth[..., i]) ** 2 for i in range(n)))
        try:
            t = threshold_otsu(grad)
        except ValueError:
            t = grad.mean()
        markers, _ = ndi.label(grad < float(config["tau_grad"]) * t)
        if markers.max() == 0:
            markers[grad.shape[0] // 2, grad.shape[1] // 2] = 1
        regions = watershed(grad, markers)
        return merge_small(regions, int(config["s_min"]))

    def fitness(self, m: Dict[str, Any], config: Config) -> float:
        f = self.cfg.get("fitness", {})
        cov_pen = 0.1 * max(0.0, f.get("coverage_target", 0.95) - m.get("coverage", 1.0))
        frag_pen = min(0.2, 0.001 * max(0, m.get("n_regions", 0) - f.get("max_regions", 500)))
        return f.get("w_oa", 0.55) * m["oa"] + f.get("w_aa", 0.45) * m["aa"] - cov_pen - frag_pen

    def pso_space(self) -> SearchSpace:
        """Search space of the PSO benchmark: only the parameters listed under hla.pso_benchmark."""
        keep = self.cfg["hla"]["pso_benchmark"]["params"]
        return SearchSpace([f for f in self.space.factors if f.name in keep])
