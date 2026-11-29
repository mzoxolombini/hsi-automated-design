"""Evaluate one configuration of one pipeline on one split.

``validation_objective`` builds the objective handed to both the HLA and the DoE opponents
(protocol rule 2: same fitness). It only ever sees the inner-train / validation pixels of the
70% training split; the 30% test split is used once, by :func:`evaluate_on_test`.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np

from ..evaluation.metrics import segmentation_metrics
from .pipeline import SegmentationPipeline
from .search_space import Config


def run_pipeline(pipe: SegmentationPipeline, cube: np.ndarray, gt: np.ndarray, config: Config,
                 train_mask: np.ndarray, eval_mask: np.ndarray, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    train_labels = np.where(train_mask, gt, 0)
    regions = pipe.segment(cube, config, rng=rng, train_labels=train_labels)
    class_map = pipe.label(regions, cube, gt, train_mask, config, seed)
    m = segmentation_metrics(gt[eval_mask], class_map[eval_mask], n_classes=int(gt.max()),
                             regions=regions[eval_mask])
    m["n_regions"] = int(len(np.unique(regions[regions > 0])))
    m["coverage"] = float((regions > 0).mean())
    m.update({f"seg_{k}": v for k, v in getattr(pipe, "last", {}).items()})
    return m


def validation_objective(pipe: SegmentationPipeline, cube: np.ndarray, gt: np.ndarray,
                         inner_train: np.ndarray, val: np.ndarray, seed: int = 0,
                         score: Optional[Callable[[Dict[str, Any], Config], float]] = None
                         ) -> Callable[[Config], tuple]:
    score = score or getattr(pipe, "fitness", None) or (lambda m, c: 0.5 * m["oa"] + 0.5 * m["aa"])

    def objective(config: Config):
        m = run_pipeline(pipe, cube, gt, config, inner_train, val, seed)
        return float(score(m, config)), pipe.evaluation_cost(config), m

    return objective


def evaluate_on_test(pipe: SegmentationPipeline, cube: np.ndarray, gt: np.ndarray, config: Config,
                     train_mask: np.ndarray, test_mask: np.ndarray, seed: int = 0) -> Dict[str, Any]:
    return run_pipeline(pipe, cube, gt, config, train_mask, test_mask, seed)
