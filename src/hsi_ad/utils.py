from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def load_yaml(path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_strand_config(paradigm: str) -> Dict[str, Any]:
    return load_yaml(CONFIG_DIR / f"{paradigm}.yaml")


def to_unit8(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float64)
    lo, hi = np.nanmin(img), np.nanmax(img)
    if hi <= lo:
        return np.zeros(img.shape, np.uint8)
    return np.round(255 * (img - lo) / (hi - lo)).astype(np.uint8)


def pca_image(cube: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    from sklearn.decomposition import PCA
    h, w, b = cube.shape
    n = max(1, min(n, b))
    return PCA(n_components=n, random_state=seed).fit_transform(cube.reshape(-1, b)).reshape(h, w, n)


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        return super().default(o)
