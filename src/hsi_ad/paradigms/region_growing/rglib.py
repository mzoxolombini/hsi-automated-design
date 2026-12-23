"""Building blocks available to every region-growing design as ``ctx.lib``."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from numba import njit
from scipy import ndimage as ndi

from ...regions import relabel


def orientation(img: np.ndarray) -> np.ndarray:
    """Direction of the Sobel gradient in degrees, in (-180, 180]."""
    x = np.asarray(img, float)
    return np.degrees(np.arctan2(ndi.sobel(x, 0), ndi.sobel(x, 1)))


# the MRG growth rule ------------------------------------------------------------------------------

@njit(cache=True)
def _grow(x, theta, cell, order, indptr, nb, limit2, t_o):
    n, d = x.shape
    region, stack, r = -np.ones(n, np.int64), np.empty(n, np.int64), 0
    for s in order:
        if region[s] >= 0:
            continue
        region[s], stack[0], top = r, s, 1
        while top:
            top -= 1
            p = stack[top]
            for e in range(indptr[p], indptr[p + 1]):
                q = nb[e]
                if region[q] >= 0 or cell[q] != cell[s]:                  # (iv) inside the cell
                    continue
                t = 0.0
                for k in range(d):
                    t += (x[q, k] - x[s, k]) ** 2
                if t > limit2:                                            # (ii) distance to the seed
                    continue
                a = abs(theta[q] - theta[s])
                if min(a, 360.0 - a) > t_o:                               # (iii) orientation of the seed
                    continue
                region[q], stack[top] = r, q
                top += 1
        r += 1
    return region


@njit(cache=True)
def _pixel_neighbours(h, w):
    indptr, nb, n = np.zeros(h * w + 1, np.int64), np.empty(8 * h * w, np.int64), 0
    for y in range(h):
        for c in range(w):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (dy or dx) and 0 <= y + dy < h and 0 <= c + dx < w:
                        nb[n] = (y + dy) * w + c + dx
                        n += 1
            indptr[y * w + c + 1] = n
    return indptr, nb[:n]


def _seed_order(value: np.ndarray, cell: np.ndarray, nbins: int) -> np.ndarray:
    """(i) Cell by cell, units in decreasing frequency of their histogram bin; ties in raster order."""
    bins = np.zeros(len(value), np.int64)
    for c in np.unique(cell):
        m = cell == c
        lo, hi = value[m].min(), value[m].max()
        bins[m] = np.minimum(((value[m] - lo) / (hi - lo + 1e-12) * nbins).astype(np.int64), nbins - 1)
    key = cell * nbins + bins
    return np.lexsort((np.arange(len(value)), -np.bincount(key)[key], cell))


def grow(space: np.ndarray, units: Optional[np.ndarray] = None, T_I: float = 0.04, T_O: float = 10.0, grid: int = 3,
         nbins: int = 256, seed_value: Optional[np.ndarray] = None, orient: Optional[np.ndarray] = None) -> np.ndarray:
    """Region map of the four-part MRG rule. The distance is the RMS difference over the channels of
    ``space``. With ``units`` (superpixel labels 0..n-1) the rule is applied to superpixels: mean
    value, circular-mean orientation, and the grid cell of the centroid."""
    space = np.asarray(space, float)
    space = space[..., None] if space.ndim == 2 else space
    h, w, d = space.shape
    seed_value = space[..., 0] if seed_value is None else np.asarray(seed_value, float)
    orient = orientation(seed_value) if orient is None else np.asarray(orient, float)
    if units is None:
        y, x = np.divmod(np.arange(h * w), w)
        values, seeds, theta = space.reshape(-1, d), seed_value.ravel(), orient.ravel()
        indptr, nb = _pixel_neighbours(h, w)
    else:
        units = relabel(units)
        rad = np.radians(orient)
        yy, xx = np.mgrid[:h, :w].astype(float)
        y, x = region_mean(units, yy)[:, 0], region_mean(units, xx)[:, 0]
        values, seeds = region_mean(units, space), region_mean(units, seed_value)[:, 0]
        theta = np.degrees(np.arctan2(region_mean(units, np.sin(rad))[:, 0], region_mean(units, np.cos(rad))[:, 0]))
        indptr, nb = region_adjacency(units)
    cell = (np.minimum(y * grid // h, grid - 1) * grid + np.minimum(x * grid // w, grid - 1)).astype(np.int64)
    region = _grow(np.ascontiguousarray(values), theta, cell, _seed_order(seeds, cell, nbins), indptr, nb,
                   T_I * T_I * d + 1e-12, float(T_O))
    return region.reshape(h, w) if units is None else region[units]


# regions ------------------------------------------------------------------------------------------

def superpixels(img: np.ndarray, n_segments: Optional[int] = None, size: Optional[float] = None,
                compactness: float = 0.1, sigma: float = 0.0) -> np.ndarray:
    """SLIC superpixels, labels 0..n-1. Give their number or their mean size in pixels."""
    from skimage.segmentation import slic
    img = np.asarray(img, float)
    n = n_segments or max(1, int(round(img.shape[0] * img.shape[1] / (size or 100))))
    return relabel(slic(img, n_segments=n, compactness=compactness, sigma=sigma, start_label=0,
                        channel_axis=-1 if img.ndim == 3 else None))


def region_size(regions: np.ndarray) -> np.ndarray:
    return np.bincount(regions.ravel())


def region_mean(regions: np.ndarray, X: np.ndarray) -> np.ndarray:
    r, x = regions.ravel(), np.asarray(X, float).reshape(regions.size, -1)
    n = np.bincount(r)
    return np.stack([np.bincount(r, x[:, k]) for k in range(x.shape[1])], axis=1) / n[:, None]


def region_std(regions: np.ndarray, X: np.ndarray) -> np.ndarray:
    x = np.asarray(X, float)
    return np.sqrt(np.maximum(region_mean(regions, x ** 2) - region_mean(regions, x) ** 2, 0))


def region_adjacency(regions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Touching regions (8-neighbourhood) as CSR: neighbours of r are nb[indptr[r]:indptr[r + 1]]."""
    from ..watershed import adjacency
    i, j = adjacency(regions)
    a, b = np.concatenate([i, j]), np.concatenate([j, i])
    order = np.lexsort((b, a))
    return np.concatenate([[0], np.cumsum(np.bincount(a, minlength=int(regions.max()) + 1))]), b[order]


def neighbour_mean(regions: np.ndarray, feats: np.ndarray) -> np.ndarray:
    """Mean of the features of the touching regions (a region without neighbours keeps its own)."""
    feats = np.asarray(feats, float)
    indptr, nb = region_adjacency(regions)
    n = np.diff(indptr)
    owner = np.repeat(np.arange(len(n)), n)
    total = np.stack([np.bincount(owner, feats[nb, k], len(n)) for k in range(feats.shape[1])], axis=1)
    return np.where(n[:, None] > 0, total / np.maximum(n, 1)[:, None], feats)


# texture ------------------------------------------------------------------------------------------

@njit(cache=True)
def _cooccurrence(q, regions, row_of, n_rows, levels):
    h, w = q.shape
    out = np.zeros((n_rows, 4, levels, levels))
    dy, dx = np.array([0, -1, -1, -1]), np.array([1, 1, 0, -1])            # 0, 45, 90, 135 degrees
    for y in range(h):
        for x in range(w):
            r = row_of[regions[y, x]]
            if r < 0:
                continue
            for k in range(4):
                v, u = y + dy[k], x + dx[k]
                if 0 <= v < h and 0 <= u < w and regions[v, u] == regions[y, x]:
                    out[r, k, q[y, x], q[v, u]] += 1
                    out[r, k, q[v, u], q[y, x]] += 1
    return out


def _haralick22(p: np.ndarray) -> np.ndarray:
    """22 Haralick, Soh and Clausi measures of normalised matrices (..., L, L); grey levels 0..L-1."""
    eps, n = 1e-12, p.shape[-1]
    i, j = np.meshgrid(np.arange(float(n)), np.arange(float(n)), indexing="ij")
    d = np.abs(i - j)

    def total(f):
        return (p * f).sum((-1, -2))

    def entropy(q, axes=(-1,)):
        return -(q * np.log(np.where(q > 0, q, 1.0))).sum(axes)

    px, py = p.sum(-1), p.sum(-2)
    mx, my = total(i), total(j)
    ci, cj = i - mx[..., None, None], j - my[..., None, None]
    sd = np.sqrt(total(ci ** 2)) * np.sqrt(total(cj ** 2))
    ks, kd = np.arange(2.0 * n - 1), np.arange(float(n))
    psum = np.stack([total(i + j == k) for k in ks], -1)
    pdif = np.stack([total(d == k) for k in kd], -1)
    average, difference = (psum * ks).sum(-1), (pdif * kd).sum(-1)
    h, top = entropy(p, (-1, -2)), np.maximum(entropy(px), entropy(py))
    outer = px[..., :, None] * py[..., None, :]
    h1 = -(p * np.log(np.where(outer > 0, outer, 1.0))).sum((-1, -2))
    h2 = entropy(outer, (-1, -2))
    return np.stack([
        total(i * j), total(d ** 2), np.where(sd > eps, total(ci * cj) / np.where(sd > eps, sd, 1), 0),
        total((ci + cj) ** 4), total((ci + cj) ** 3), total(d), (p ** 2).sum((-1, -2)), h,
        total(1 / (1 + d)), p.max((-1, -2)), total(ci ** 2), average,
        (psum * (ks - average[..., None]) ** 2).sum(-1), entropy(psum),
        (pdif * (kd - difference[..., None]) ** 2).sum(-1), entropy(pdif),
        np.where(top > eps, (h - h1) / np.where(top > eps, top, 1), 0),
        np.sqrt(np.maximum(0, 1 - np.exp(-2 * (h2 - h)))),
        total(1 / (1 + d / n)), total(1 / (1 + d ** 2 / n ** 2)), total(1 / (1 + d ** 2)), difference], -1)


def glcm88(regions: np.ndarray, img: np.ndarray, rows=None, levels: int = 8) -> np.ndarray:
    """88 GLCM features (22 measures x 4 directions, distance 1) of ``img`` inside each region.
    A region without a pair of neighbouring pixels in a direction has zeros there."""
    img = np.asarray(img, float)
    lo, hi = img.min(), img.max()
    q = np.minimum(((img - lo) / (hi - lo + 1e-12) * levels).astype(np.int64), levels - 1)
    n = int(regions.max()) + 1
    rows = np.arange(n) if rows is None else np.asarray(rows, np.int64)
    out = np.zeros((len(rows), 88))
    for s in range(0, len(rows), 4096):
        part = rows[s:s + 4096]
        row_of = -np.ones(n, np.int64)
        row_of[part] = np.arange(len(part))
        g = _cooccurrence(q, regions.astype(np.int64), row_of, len(part), levels)
        count = g.sum((-1, -2), keepdims=True)
        f = _haralick22(g / np.where(count > 0, count, 1))
        f[count[..., 0, 0] == 0] = 0
        out[s:s + len(part)] = f.reshape(len(part), 88)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
