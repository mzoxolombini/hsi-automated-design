"""Strand 2 – region growing (thesis Ch. 8).

Baseline (MRG-ASVM, transferred to hyperspectral data): regions are grown pixel by pixel on the
V channel of a PCA false-colour image. The growth rule has four parts, which any design proposed
by the LLM search must keep to count as region growing:

  (i)   seeds taken in order of histogram frequency
  (ii)  a threshold T_I on the distance between a candidate and its seed
  (iii) an orientation constraint T_O on the gradient direction
  (iv)  growth confined to the cells of a g x g grid

Regions are described by GLCM, mean and std features and labelled by an SVM trained on the
regions that contain training pixels. The LLM search (``hsi_ad.hla.llm``) may replace the two
plug-in functions ``grow_regions`` and ``describe_regions``; the DoE opponents may only change the
six factors of the strand config.

Note: this is a faithful-in-structure reimplementation for the repository. Check the details of
the growth rule against Section "MRG adaptation" of the thesis before reporting numbers from it.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Callable, Dict, Optional

import numpy as np
from scipy import ndimage as ndi
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ...core.pipeline import SegmentationPipeline, register
from ...core.search_space import Config
from ...utils import pca_image


def v_channel(cube: np.ndarray) -> np.ndarray:
    pcs = pca_image(cube, 3)
    lo, hi = pcs.min((0, 1)), pcs.max((0, 1))
    rgb = (pcs - lo) / np.where(hi > lo, hi - lo, 1)
    return rgb.max(axis=2)                                  # HSV value channel


def grow_regions(v: np.ndarray, params: Config) -> np.ndarray:
    """Baseline MRG growth rule on the V channel. Returns regions numbered 1..R."""
    T_I = float(params["intensity_threshold"])
    T_O = np.deg2rad(float(params["orientation_threshold"]))
    g = int(params["grid"])
    gy, gx = np.gradient(ndi.gaussian_filter(v, 1.0))
    theta = np.mod(np.arctan2(gy, gx), np.pi)                # undirected orientation in [0, pi)
    h, w = v.shape
    cell = (np.minimum(np.arange(h) * g // h, g - 1)[:, None] * g + np.minimum(np.arange(w) * g // w, g - 1)[None, :])
    q = np.round(v * 255).astype(int)
    regions = np.zeros((h, w), dtype=np.int64)
    nxt = 0
    for c in range(g * g):
        in_cell = cell == c
        vals, counts = np.unique(q[in_cell], return_counts=True)
        for val in vals[np.argsort(-counts, kind="stable")]:              # (i) histogram-frequency seeds
            for sy, sx in zip(*np.nonzero(in_cell & (q == val) & (regions == 0))):
                if regions[sy, sx]:
                    continue
                nxt += 1
                regions[sy, sx] = nxt
                dq = deque([(sy, sx)])
                vs, ts = v[sy, sx], theta[sy, sx]
                while dq:
                    y, x = dq.popleft()
                    for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                        if not (0 <= ny < h and 0 <= nx < w) or regions[ny, nx] or cell[ny, nx] != c:  # (iv)
                            continue
                        if abs(v[ny, nx] - vs) >= T_I:                                           # (ii)
                            continue
                        dth = abs(theta[ny, nx] - ts)
                        if min(dth, np.pi - dth) >= T_O:                                         # (iii)
                            continue
                        regions[ny, nx] = nxt
                        dq.append((ny, nx))
    return regions


def _glcm_pairs(q16: np.ndarray, regions: np.ndarray, n_reg: int):
    """Contrast and homogeneity of the per-region grey-level co-occurrences at offsets (0,1), (1,0)."""
    con = np.zeros(n_reg + 1)
    hom = np.zeros(n_reg + 1)
    cnt = np.zeros(n_reg + 1)
    for a, b, ra, rb in ((q16[:, :-1], q16[:, 1:], regions[:, :-1], regions[:, 1:]),
                         (q16[:-1, :], q16[1:, :], regions[:-1, :], regions[1:, :])):
        same = ra == rb
        r = ra[same]
        d = (a[same] - b[same]).astype(float)
        np.add.at(con, r, d ** 2)
        np.add.at(hom, r, 1 / (1 + np.abs(d)))
        np.add.at(cnt, r, 1)
    cnt[cnt == 0] = 1
    return con / cnt, hom / cnt


def describe_regions(cube: np.ndarray, v: np.ndarray, regions: np.ndarray, params: Config) -> np.ndarray:
    """Feature matrix (R+1, d): row r describes region r. Feature set chosen by params['feature_set']."""
    n_reg = int(regions.max())
    pcs = pca_image(cube, 10)
    idx = regions.ravel()
    size = np.bincount(idx, minlength=n_reg + 1).astype(float)
    size[size == 0] = 1
    mean = np.stack([np.bincount(idx, pcs[..., i].ravel(), n_reg + 1) / size for i in range(pcs.shape[2])], 1)
    sq = np.bincount(idx, pcs[..., 0].ravel() ** 2, n_reg + 1) / size
    std = np.sqrt(np.maximum(sq - mean[:, 0] ** 2, 0))[:, None]
    con, hom = _glcm_pairs(np.round(v * 15).astype(int), regions, n_reg)
    glcm = np.stack([con, hom], 1)
    fs = params.get("feature_set", "glcm_mean")
    parts = {"glcm": [glcm], "mean": [mean], "glcm_mean": [glcm, mean], "mean_pcstd": [mean, std],
             "glcm_mean_std": [glcm, mean, std]}[fs]
    return np.concatenate(parts, axis=1)


def _svm(params: Config) -> Any:
    k = str(params.get("kernel", "linear"))
    if k == "linear":
        svc = SVC(kernel="linear", C=float(params["C"]))
    else:
        mult = float(k.split("_")[1])
        svc = SVC(kernel="rbf", C=float(params["C"]), gamma="scale")
        svc._gamma_mult = mult                              # applied after fitting the scaler
    return svc


@register("region_growing")
class RegionGrowingPipeline(SegmentationPipeline):
    def __init__(self, cfg: Dict[str, Any], grow_fn: Optional[Callable] = None,
                 describe_fn: Optional[Callable] = None):
        super().__init__(cfg)
        self.grow_fn = grow_fn or grow_regions
        self.describe_fn = describe_fn or describe_regions
        self._v = None

    def segment(self, cube, config, rng=None, train_labels=None):
        self._v = v_channel(cube)
        return self.grow_fn(self._v, config)

    def label(self, regions, cube, gt, train_mask, config, seed=0):
        v = self._v if self._v is not None else v_channel(cube)
        F = self.describe_fn(cube, v, regions, config)
        r_tr = regions[train_mask]
        y_tr = gt[train_mask]
        scaler = StandardScaler().fit(F[r_tr])
        svc = _svm(config)
        if hasattr(svc, "_gamma_mult"):                      # RBF at mult x gamma0 (sklearn "scale")
            Xs = scaler.transform(F[r_tr])
            svc.set_params(gamma=svc._gamma_mult / (Xs.shape[1] * Xs.var() + 1e-12))
        model = make_pipeline(scaler, svc).fit(F[r_tr], y_tr)
        region_cls = model.predict(F)
        return region_cls[regions]
