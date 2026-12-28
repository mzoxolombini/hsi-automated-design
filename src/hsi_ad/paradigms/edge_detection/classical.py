"""Classical edge detectors on the 8-bit PC1 image, with OpenCV."""
from __future__ import annotations

from itertools import product
from typing import Any, Dict, List

import cv2
import numpy as np


def settings_from_config(spec: Dict[str, Any]) -> Dict[str, List[Any]]:
    """Ordered settings of each detector; gene value j > 0 selects the j-th (0: absent)."""
    c, g = spec["canny"], spec["gabor"]
    return {"canny": [(t[0], t[1], a) for t, a in product(c["thresholds"], c["apertures"])],
            "sobel": list(spec["sobel"]["kernels"]),
            "laplacian": list(spec["laplacian"]["kernels"]),
            "gabor": list(product(g["orientations"], g["wavelengths"], g["bandwidths"]))}


def _scale(x: np.ndarray) -> np.ndarray:
    top = np.percentile(x, 99.5)
    return np.clip(x / (top if top > 0 else 1.0), 0, 1)


def detect(family: str, setting: Any, image: np.ndarray) -> np.ndarray:
    """Edge map in [0, 1]."""
    if family == "canny":
        lo, hi, aperture = setting
        return cv2.Canny(image, lo, hi, apertureSize=aperture, L2gradient=True) / 255.0
    x = image.astype(np.float64)
    if family == "sobel":
        return _scale(np.hypot(cv2.Sobel(x, cv2.CV_64F, 1, 0, ksize=setting), cv2.Sobel(x, cv2.CV_64F, 0, 1, ksize=setting)))
    if family == "laplacian":
        return _scale(np.abs(cv2.Laplacian(x, cv2.CV_64F, ksize=setting)))
    if family == "gabor":
        n, lam, b = setting
        sigma = lam / np.pi * np.sqrt(np.log(2) / 2) * (2 ** b + 1) / (2 ** b - 1)
        energy = 0.0
        for k in range(n):
            even, odd = (cv2.getGaborKernel((31, 31), sigma, k * np.pi / n, lam, 0.5, psi, ktype=cv2.CV_64F)
                         for psi in (0.0, np.pi / 2))
            even = even - even.mean()                      # no response to a constant image
            energy = np.maximum(energy, np.hypot(*(cv2.filter2D(x, -1, kernel, borderType=cv2.BORDER_REFLECT)
                                                   for kernel in (even, odd))))
        return _scale(energy)
    raise ValueError(f"unknown detector {family!r}")
