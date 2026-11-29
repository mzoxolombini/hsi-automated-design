"""Strand 1 – multilevel thresholding (thesis Ch. 7).

LLA: a GA that searches k thresholds maximising Otsu's between-class variance on the first
principal component. HLA: ILS, SA, meta-GA or DE configure the GA's hyperparameters. Every
configured GA run is capped at the same number of Otsu evaluations (``otsu_evaluations[k]`` in
the strand config), so configurations compete on equal terms; the number of configurations each
HLA or DoE opponent may try is the strand ``budget``.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy import ndimage as ndi

from ...core.pipeline import SegmentationPipeline, register
from ...core.search_space import Config
from ...utils import pca_image, to_unit8


class OtsuObjective:
    """Vectorised multilevel Otsu between-class variance on a 256-bin histogram."""

    def __init__(self, hist: np.ndarray):
        p = hist.astype(float) / max(hist.sum(), 1)
        lv = np.arange(len(p))
        self.P = np.concatenate([[0.0], np.cumsum(p)])
        self.S = np.concatenate([[0.0], np.cumsum(p * lv)])
        self.mu_t = self.S[-1]
        self.total_var = float((p * (lv - self.mu_t) ** 2).sum()) or 1.0
        self.calls = 0

    def __call__(self, thresholds: np.ndarray) -> float:
        self.calls += 1
        t = np.unique(np.clip(np.asarray(thresholds, int), 0, 254))
        edges = np.concatenate([[0], t + 1, [len(self.P) - 1]])
        w = self.P[edges[1:]] - self.P[edges[:-1]]
        s = self.S[edges[1:]] - self.S[edges[:-1]]
        ok = w > 0
        return float((s[ok] ** 2 / w[ok]).sum() - self.mu_t ** 2)

    def ratio(self, thresholds) -> float:
        return self(thresholds) / self.total_var


def ga_thresholds(obj: OtsuObjective, k: int, population: int, generations: int, pc: float, pm: float,
                  rng: np.random.Generator, tournament: int = 3) -> np.ndarray:
    """Baseline GA thresholder. Uses exactly population x generations objective calls."""
    pop = np.sort(rng.integers(0, 255, (population, k)), axis=1)
    fit = np.array([obj(x) for x in pop])
    for _ in range(generations - 1):
        elite = pop[fit.argmax()].copy()
        children = [elite]
        while len(children) < population:
            a, b = (pop[max(rng.choice(population, min(tournament, population), replace=False), key=lambda i: fit[i])]
                    for _ in range(2))
            c = np.where(rng.random(k) < 0.5, a, b) if rng.random() < pc else a.copy()
            m = rng.random(k) < pm
            c[m] = np.clip(c[m] + rng.normal(0, 20, m.sum()).astype(int), 0, 254)
            children.append(np.sort(c))
        pop = np.array(children)
        fit = np.concatenate([[fit.max()], [obj(x) for x in pop[1:]]])
    return pop[fit.argmax()]


@register("thresholding")
class ThresholdingPipeline(SegmentationPipeline):
    def __init__(self, cfg: Dict[str, Any], k: Optional[int] = None):
        super().__init__(cfg)
        self.k = int(k or cfg["baseline"]["k_values"][0])
        self.last: Dict[str, Any] = {}

    def otsu_cap(self) -> int:
        return int(self.cfg.get("otsu_evaluations", {}).get(str(self.k), 10 ** 9))

    def generations_for(self, config: Config) -> int:
        return max(1, min(int(config["generations"]), self.otsu_cap() // int(config["population"])))

    def segment(self, cube, config, rng=None, train_labels=None):
        rng = rng or np.random.default_rng(0)
        img = to_unit8(pca_image(cube, 1)[..., 0])
        obj = OtsuObjective(np.bincount(img.ravel(), minlength=256))
        th = ga_thresholds(obj, self.k, int(config["population"]), self.generations_for(config),
                           float(config["pc"]), float(config["pm"]), rng)
        levels = np.digitize(img, np.unique(th) + 1)
        regions = np.zeros(img.shape, dtype=np.int64)
        nxt = 0
        for lv in np.unique(levels):                       # connected components of each level
            lab, n = ndi.label(levels == lv)
            regions[lab > 0] = lab[lab > 0] + nxt
            nxt += n
        self.last = {"thresholds": th.tolist(), "otsu_ratio": obj.ratio(th), "otsu_calls": obj.calls}
        return regions

    def fitness(self, metrics: Dict[str, Any], config: Config) -> float:
        # configurators maximise the Otsu objective the GA reached (normalised by total variance)
        return float(self.last["otsu_ratio"])
