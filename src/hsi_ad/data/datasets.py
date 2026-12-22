"""Loading the four benchmark scenes and a synthetic scene for the tests."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import scipy.io as sio

from ..utils import load_config

DATASETS = ["indian_pines", "pavia_university", "salinas_valley", "botswana"]


@dataclass
class Scene:
    name: str
    cube: np.ndarray            # (H, W, B) float32
    gt: np.ndarray              # (H, W) int, 0 = unlabelled, classes 1..C
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return int(self.gt.max())


def _read(path: Path, key: Optional[str]) -> np.ndarray:
    mat = sio.loadmat(path)
    if key and key in mat:
        return mat[key]
    arrays = [v for k, v in mat.items() if not k.startswith("__") and isinstance(v, np.ndarray)]
    if not arrays:
        raise KeyError(f"no array found in {path}")
    return max(arrays, key=lambda a: a.size)


def load_scene(name: str, data_dir: str | Path = "data/raw") -> Scene:
    if name == "synthetic":
        return synthetic_scene()
    cfg = load_config("datasets")
    if name not in cfg:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(cfg)}")
    c = cfg[name]
    data_dir = Path(data_dir)
    cube_path = data_dir / c["file"]
    if not cube_path.exists():
        raise FileNotFoundError(f"{cube_path} not found. See data/README.md for where to get it.")
    cube = _read(cube_path, c.get("cube_key"))
    gt_path = data_dir / c.get("gt_file", c["file"])
    gt = _read(gt_path, c.get("gt_key"))
    if list(cube.shape) != list(c["shape"]) or cube.shape[:2] != gt.shape:
        raise ValueError(f"{name}: cube {cube.shape}, ground truth {gt.shape}, expected {c['shape']}")
    if int((gt > 0).sum()) != c["labelled"] or int(gt.max()) != c["classes"]:
        raise ValueError(f"{name}: {(gt > 0).sum()} labelled pixels in {gt.max()} classes, "
                         f"expected {c['labelled']} in {c['classes']}")
    return Scene(name, cube.astype(np.float64), gt.astype(np.int64), meta=c)


def synthetic_scene(h: int = 40, w: int = 40, bands: int = 30, n_classes: int = 4, noise: float = 0.05,
                    seed: int = 0) -> Scene:
    """Piecewise-constant scene with class-specific Gaussian spectra. Used by the tests and `hsi-ad demo`."""
    rng = np.random.default_rng(seed)
    gt = np.zeros((h, w), dtype=np.int64)
    gt[: h // 2, : w // 2] = 1
    gt[: h // 2, w // 2:] = 2
    gt[h // 2:, : w // 2] = 3
    gt[h // 2:, w // 2:] = 4 if n_classes >= 4 else 3
    wl = np.linspace(0, 1, bands)
    centres = rng.uniform(0.1, 0.9, size=n_classes)
    spectra = np.stack([np.exp(-((wl - c) ** 2) / 0.05) for c in centres])
    cube = spectra[gt - 1] + noise * rng.standard_normal((h, w, bands))
    gt[rng.random((h, w)) < 0.15] = 0          # some unlabelled pixels, as in the real scenes
    return Scene("synthetic", cube.astype(np.float32), gt, meta={"classes": n_classes})
