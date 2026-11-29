"""Classification stage shared by all strands (spectral-spatial majority labelling).

A classifier trained on the spectra of labelled training pixels predicts a class for every pixel;
each region then takes the class predicted most often among its pixels. Only training pixels are
used, so the test split never leaks into labelling.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_classifier(name: str = "svm", seed: int = 0, **kw):
    name = name.lower()
    if name == "svm":
        clf = SVC(kernel=kw.get("kernel", "rbf"), C=kw.get("C", 100.0), gamma=kw.get("gamma", "scale"))
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=kw.get("n_estimators", 200), random_state=seed, n_jobs=-1)
    elif name == "knn":
        clf = KNeighborsClassifier(n_neighbors=kw.get("k", 5))
    else:
        raise ValueError(f"unknown classifier {name!r}")
    return make_pipeline(StandardScaler(), clf)


def pixel_predictions(cube: np.ndarray, gt: np.ndarray, train_mask: np.ndarray, classifier: str = "svm",
                      seed: int = 0, n_components: Optional[int] = 30) -> np.ndarray:
    h, w, b = cube.shape
    X = cube.reshape(-1, b)
    if n_components and b > n_components:
        X = PCA(n_components=n_components, random_state=seed).fit_transform(X)
    clf = make_classifier(classifier, seed=seed)
    tr = train_mask.ravel()
    clf.fit(X[tr], gt.ravel()[tr])
    return clf.predict(X).reshape(h, w)


def majority_vote(regions: np.ndarray, pixel_pred: np.ndarray) -> np.ndarray:
    """Every pixel of region r gets the most frequent pixel prediction in r. Region 0 keeps pixel labels."""
    out = pixel_pred.copy()
    r = regions.ravel()
    p = pixel_pred.ravel()
    mask = r > 0
    if not mask.any():
        return out
    n_cls = int(p.max()) + 1
    counts = np.zeros((int(r.max()) + 1, n_cls), dtype=np.int64)
    np.add.at(counts, (r[mask], p[mask]), 1)
    winner = counts.argmax(axis=1)
    flat = out.ravel()
    flat[mask] = winner[r[mask]]
    return flat.reshape(pixel_pred.shape)


def label_regions(regions: np.ndarray, cube: np.ndarray, gt: np.ndarray, train_mask: np.ndarray,
                  classifier: str = "svm", seed: int = 0, pixel_pred: Optional[np.ndarray] = None) -> np.ndarray:
    if pixel_pred is None:
        pixel_pred = pixel_predictions(cube, gt, train_mask, classifier, seed)
    return majority_vote(regions, pixel_pred)
