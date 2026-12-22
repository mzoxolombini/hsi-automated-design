"""Binary grasshopper optimisation (Saremi et al., 2017) as a feature-selection wrapper: MRG-ASVM."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from .harness import fit_predict


def select_features(x: np.ndarray, y: np.ndarray, classifier, grasshoppers: int = 10, iterations: int = 20,
                    alpha: float = 0.99, train_fraction: float = 0.70, seed: int = 0, c_max: float = 1.0,
                    c_min: float = 1e-5, f: float = 0.5, l: float = 1.5) -> np.ndarray:
    """Mask that minimises alpha * error + (1 - alpha) * share of features kept. The error is that of
    the classifier trained on 70% of the training regions and tested on the other 30%."""
    rng, d = np.random.default_rng(seed), x.shape[1]
    stratify = y if np.bincount(y)[np.unique(y)].min() >= 2 else None
    tr, te = train_test_split(np.arange(len(y)), train_size=train_fraction, stratify=stratify, random_state=seed)

    def score(mask):
        if not mask.any():
            return 1.0
        error = np.mean(fit_predict(x, tr, y[tr], classifier, mask)[te] != y[te])
        return alpha * error + (1 - alpha) * mask.mean()

    def binarise(p):
        return rng.random(p.shape) < 1 / (1 + np.exp(-10 * (p - 0.5)))

    pos = rng.random((grasshoppers, d))
    masks = binarise(pos)
    values = np.array([score(m) for m in masks])
    b = int(values.argmin())
    best, best_value, target = masks[b].copy(), values[b], pos[b].copy()
    for t in range(iterations):
        c = c_max - t * (c_max - c_min) / max(iterations - 1, 1)
        new = np.empty_like(pos)
        for i in range(grasshoppers):
            diff = pos - pos[i]
            dist = np.linalg.norm(diff, axis=1)
            unit = diff / np.where(dist > 0, dist, 1)[:, None]
            r = 2 + np.mod(dist, 2)                                       # distances mapped to [2, 4)
            force = f * np.exp(-r / l) - np.exp(-r)
            force[i] = 0
            new[i] = np.clip(c * (c / 2 * force[:, None] * unit).sum(axis=0) + target, 0, 1)
        pos, masks = new, binarise(new)
        values = np.array([score(m) for m in masks])
        b = int(values.argmin())
        if values[b] < best_value:
            best, best_value, target = masks[b].copy(), values[b], pos[b].copy()
    return best
