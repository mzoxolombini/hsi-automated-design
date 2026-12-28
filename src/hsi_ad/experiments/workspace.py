"""What the four paradigms share on one scene: the prepared images, the 30 splits, the SVM and its
pixel labels. Everything is stored under ``<out>/shared/<scene>/`` and reused."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .. import classify, seeding
from ..data import Prepared, load_scene
from ..data.splits import Split, design_split, stratified_split
from ..utils import load_config, load_json, save_json


class Workspace:
    def __init__(self, dataset: str, data_dir="data/raw", out="results", protocol: Optional[Dict[str, Any]] = None,
                 scene=None):
        self.dataset, self.out = dataset, Path(out)
        self.protocol = protocol or load_config("protocol")
        self.scene = scene or load_scene(dataset, data_dir)
        self.prepared = Prepared(self.scene, self.protocol["preprocessing"]["variance"])
        self.gt = self.scene.gt
        self.shared = self.out / "shared" / dataset

    def folder(self, paradigm: str) -> Path:
        return self.out / paradigm / self.dataset

    @cached_property
    def seeds(self) -> Dict[str, Any]:
        """The master seed of the scene and the 30 split seeds drawn from it."""
        path = self.shared / "seeds.json"
        if not path.exists():
            m = seeding.master(self.protocol["master_seed"])
            save_json(path, {"master_seed": m, "splits": seeding.split_seeds(m, self.protocol["splits"]["test_runs"])})
        return load_json(path)

    @cached_property
    def splits(self) -> List[Split]:
        c = self.protocol["splits"]
        return [stratified_split(self.gt, s, c["train_fraction"], c["minimum_per_class"]) for s in self.seeds["splits"]]

    @cached_property
    def design_mask(self) -> np.ndarray:
        c = self.protocol["splits"]
        return design_split(self.gt, self.protocol["design_split"]["seed"], c["train_fraction"], c["minimum_per_class"])

    @cached_property
    def svm(self) -> Dict[str, float]:
        """C and gamma, chosen once on the training pixels of the first split."""
        path = self.shared / "svm.json"
        if not path.exists():
            c = self.protocol["svm"]
            C, gamma = classify.tune_svm(self.prepared.features, self.gt, self.splits[0].order, c,
                                         self.dataset in c["halving"])
            save_json(path, {"C": C, "gamma": gamma})
        return load_json(path)

    @cached_property
    def pixel_labels(self) -> np.ndarray:
        """SVM labels of all pixels, one map per split."""
        path = self.shared / "pixel_labels.npz"
        if not path.exists():
            maps = [classify.pixel_labels(self.prepared.features, self.gt, s.order, self.svm["C"], self.svm["gamma"])
                    for s in self.splits]
            np.savez_compressed(path, labels=np.stack(maps).astype(np.uint8))
        return np.load(path)["labels"].astype(np.int64)

    def rng_seeds(self, n: int, stream: int) -> List[int]:
        """Seeds for the runs of an experiment, drawn from the master seed of the scene."""
        return seeding.draw_seeds(self.seeds["master_seed"], n, stream)
