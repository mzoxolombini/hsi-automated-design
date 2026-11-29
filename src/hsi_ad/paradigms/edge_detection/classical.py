"""Parameterised classical edge detectors: the primitive pool of the HED hyper-heuristic."""
from __future__ import annotations

from itertools import product
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def variants(spec: Dict[str, Dict[str, list]]) -> Dict[str, List[Tuple]]:
    """All parameter variants of each detector family, from the strand config."""
    out = {}
    if "canny" in spec:
        out["canny"] = [(tuple(t), a) for t, a in product(spec["canny"]["thresholds"], spec["canny"]["apertures"])]
    if "sobel" in spec:
        out["sobel"] = [(k,) for k in spec["sobel"]["ksize"]]
    if "laplacian" in spec:
        out["laplacian"] = [(k,) for k in spec["laplacian"]["ksize"]]
    if "gabor" in spec:
        g = spec["gabor"]
        out["gabor"] = list(product(g["orientations"], g["wavelengths"], g["bandwidths"]))
    return out


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.abs(x).astype(np.float32)
    m = x.max()
    return x / m if m > 0 else x


def detect(family: str, params: Tuple, gray: np.ndarray) -> np.ndarray:
    """Edge-strength map in [0, 1] for an 8-bit grey image."""
    if family == "canny":
        (lo, hi), ap = params
        return cv2.Canny(gray, lo, hi, apertureSize=ap).astype(np.float32) / 255.0
    if family == "sobel":
        (k,) = params
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
        return _norm(np.hypot(gx, gy))
    if family == "laplacian":
        (k,) = params
        return _norm(cv2.Laplacian(gray, cv2.CV_64F, ksize=k))
    if family == "gabor":
        n_or, lam, bw = params
        sigma = lam / np.pi * np.sqrt(np.log(2) / 2) * (2 ** bw + 1) / (2 ** bw - 1)
        resp = [cv2.filter2D(gray.astype(np.float32), cv2.CV_32F,
                             cv2.getGaborKernel((21, 21), sigma, np.pi * i / n_or, lam, 0.5, 0, ktype=cv2.CV_32F))
                for i in range(n_or)]
        return _norm(np.max(np.abs(resp), axis=0))
    raise ValueError(f"unknown detector family {family!r}")
