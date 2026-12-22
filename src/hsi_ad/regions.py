"""Region maps: connected regions, majority voting, reconstruction."""
from __future__ import annotations

import numpy as np
from skimage.measure import label


def relabel(regions: np.ndarray) -> np.ndarray:
    """Region ids 0..n-1."""
    return np.unique(regions, return_inverse=True)[1].reshape(regions.shape)


def connected_regions(classes: np.ndarray) -> np.ndarray:
    """8-connected regions of equal value, ids 0..n-1."""
    return relabel(label(classes.astype(np.int64) + 1, background=0, connectivity=2))


def majority_vote(regions: np.ndarray, pixel_labels: np.ndarray) -> np.ndarray:
    """Every pixel takes the most frequent pixel label of its region (ties: smaller class)."""
    r, p = regions.ravel(), pixel_labels.ravel()
    k = int(p.max()) + 1
    votes = np.bincount(r * k + p, minlength=(int(r.max()) + 1) * k).reshape(-1, k)
    return votes.argmax(axis=1)[regions]


def reconstruct(groups: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Every pixel replaced by the mean of its group (grey-level class or region)."""
    g = groups.ravel()
    n = np.maximum(np.bincount(g), 1)
    return (np.bincount(g, image.ravel().astype(float)) / n)[groups]
