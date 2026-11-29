"""Common interface for the four classical segmentation paradigms.

A pipeline turns a hyperspectral cube into a region map (segmentation stage). Region maps are
turned into class maps by :func:`hsi_ad.core.labelling.label_regions` (classification stage),
which is shared by every paradigm so that baselines and automated designs are labelled the same way.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type

import numpy as np

from .search_space import Config, SearchSpace

PARADIGMS: Dict[str, Type["SegmentationPipeline"]] = {}


def register(name: str):
    def deco(cls):
        PARADIGMS[name] = cls
        cls.paradigm = name
        return cls
    return deco


class SegmentationPipeline(ABC):
    paradigm: str = "base"

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.space = SearchSpace.from_config(cfg["search_space"], cfg.get("baseline", {}).get("defaults"))

    def default_config(self) -> Config:
        cfg = self.space.default()
        cfg.update(self.cfg.get("baseline", {}).get("defaults", {}))
        return cfg

    @abstractmethod
    def segment(self, cube: np.ndarray, config: Config, rng: Optional[np.random.Generator] = None,
                train_labels: Optional[np.ndarray] = None) -> np.ndarray:
        """Return an integer region map (H, W). 0 means unassigned."""

    def classifier_for(self, config: Config) -> str:
        return str(config.get("classifier", "svm"))

    def label(self, regions: np.ndarray, cube: np.ndarray, gt: np.ndarray, train_mask: np.ndarray,
              config: Config, seed: int = 0) -> np.ndarray:
        """Region map -> class map. Default: pixel SVM + per-region majority vote."""
        from .labelling import label_regions
        return label_regions(regions, cube, gt, train_mask, self.classifier_for(config), seed)

    def evaluation_cost(self, config: Config) -> int:
        """Budget units consumed by one full-pipeline evaluation of ``config``."""
        return 1


def get_pipeline(name: str, cfg: Dict[str, Any]) -> SegmentationPipeline:
    from .. import paradigms  # noqa: F401  (registers the four strands)
    if name not in PARADIGMS:
        raise KeyError(f"unknown paradigm {name!r}; known: {sorted(PARADIGMS)}")
    return PARADIGMS[name](cfg)
