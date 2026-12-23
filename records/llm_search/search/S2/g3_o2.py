import numpy as np
from scipy import ndimage as ndi

DESCRIPTION = "Context-fused MRG: seed-referenced pixel growth on lightly smoothed ten-PC vectors (seeds and orientation from smoothed PC1) yielding small pure regions, each described by its mean over a multi-scale Gaussian pyramid of the PCs, its mean spectrum and grouped band means, PC spread, the mean raw and mid-scale PCs of its touching regions and its size, classified by an RBF SVM."

PARAMS = {
    "grow_sigma": 1.0,
    "T_I": 0.35,
    "T_O": 20.0,
    "grid": 3,
    "nbins": 256,
    "n_pcs": 10,
    "context_sigmas": [1.0, 2.0, 4.0, 8.0, 16.0],
    "neighbour_sigma": 3.0,
    "band_groups": 16,
    "eps": 1e-12,
    "nan_fill": 0.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 20.0, "gamma": "scale"}

LABELING = "region"


def _smooth(img, s):
    if s <= 0:
        return img.astype(np.float64)
    if img.ndim == 2:
        return ndi.gaussian_filter(img.astype(np.float64), sigma=s)
    return ndi.gaussian_filter(img.astype(np.float64), sigma=(s, s, 0))


def segment(ctx, params):
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    space = _smooth(pcs, params["grow_sigma"])
    pc1 = space[:, :, 0]
    lo, hi = pc1.min(), pc1.max()
    seed_value = (pc1 - lo) / (hi - lo + params["eps"])
    orient = ctx.lib.orientation(seed_value)
    return ctx.grow(space, units=None, T_I=params["T_I"], T_O=params["T_O"],
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed_value, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)

    stack = [pcs]
    for s in params["context_sigmas"]:
        stack.append(_smooth(pcs, s))
    ctx_img = np.concatenate(stack, axis=2)
    m_ctx = np.asarray(lib.region_mean(regions, ctx_img), dtype=np.float64)

    m_pcs = np.asarray(lib.region_mean(regions, pcs), dtype=np.float64)
    s_pcs = np.asarray(lib.region_std(regions, pcs), dtype=np.float64)
    n_pcs = np.asarray(lib.neighbour_mean(regions, m_pcs), dtype=np.float64)

    mid = _smooth(pcs, params["neighbour_sigma"])
    m_mid = np.asarray(lib.region_mean(regions, mid), dtype=np.float64)
    n_mid = np.asarray(lib.neighbour_mean(regions, m_mid), dtype=np.float64)

    bands = ctx.bands
    B = bands.shape[2]
    g = max(1, min(int(params["band_groups"]), B))
    groups = np.array_split(np.arange(B), g)
    grouped = np.stack([bands[..., idx].mean(axis=2) for idx in groups], axis=2)
    m_groups = np.asarray(lib.region_mean(regions, grouped), dtype=np.float64)
    m_bands = np.asarray(lib.region_mean(regions, bands), dtype=np.float64)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)

    F = np.hstack([
        m_ctx[rows],
        m_bands[rows],
        m_groups[rows],
        s_pcs[rows],
        n_pcs[rows],
        n_mid[rows],
        size[rows],
    ])
    fill = params["nan_fill"]
    return np.nan_to_num(F, nan=fill, posinf=fill, neginf=fill).astype(np.float64)
