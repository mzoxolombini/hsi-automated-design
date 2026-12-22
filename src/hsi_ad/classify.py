"""Pixel classification shared by thresholding, watershed and edge detection (Ch. 6).

An RBF SVM on the standardised 99%-variance PCs. C and gamma are chosen once per dataset by
five-fold cross-validation on the training pixels of the first split; the classifier is then
trained once per split and shared by every method, so only the regions differ between methods.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import GridSearchCV, HalvingGridSearchCV, StratifiedKFold
from sklearn.svm import SVC

from .data.preprocessing import standardise


def tune_svm(features: np.ndarray, gt: np.ndarray, train: np.ndarray, cfg: Dict[str, Any], halving: bool,
             seed: int = 0) -> Tuple[float, float]:
    x, y = standardise(features)[train], gt[train]
    lo, hi, step = cfg["C_exponents"]
    glo, ghi, gstep = cfg["gamma_exponents"]
    grid = {"C": [2.0 ** e for e in range(lo, hi + 1, step)], "gamma": [2.0 ** e for e in range(glo, ghi + 1, gstep)]}
    cv = StratifiedKFold(cfg["folds"], shuffle=True, random_state=seed)
    if halving:
        search = HalvingGridSearchCV(SVC(kernel="rbf"), grid, cv=cv, random_state=seed, n_jobs=-1)
    else:
        search = GridSearchCV(SVC(kernel="rbf"), grid, cv=cv, n_jobs=-1)
    search.fit(x, y)
    return float(search.best_params_["C"]), float(search.best_params_["gamma"])


def pixel_labels(features: np.ndarray, gt: np.ndarray, train: np.ndarray, C: float, gamma: float) -> np.ndarray:
    """SVM label of every pixel of the scene."""
    z = standardise(features)
    model = SVC(kernel="rbf", C=C, gamma=gamma, cache_size=500).fit(z[train], gt[train])
    return model.predict(z.reshape(-1, z.shape[2])).reshape(gt.shape)
