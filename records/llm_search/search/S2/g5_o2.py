import numpy as np
from scipy import ndimage as ndi

DESCRIPTION = "Combined context-fused MRG: seed-referenced pixel growth on lightly smoothed ten-PC vectors (seeds and orientation from smoothed PC1), each small region described by a wide multi-scale Gaussian PC pyramid reaching sigma 32 (Parent 1's stronger IP group accuracy) plus an intermediate sigma 24, the up-weighted mean PCs and PC spread of its touching regions (Parent 2's perfect Botswana group accuracy), a compact band-group mean spectrum, PC spread and log size, classified by an RBF SVM with C between the parents."

PARAMS = {
    "grow_sigma": 1.0,
    "T_I": 0.32,
    "T_O": 20.0,
    "grid": 3,
    "nbins": 256,
    "n_pcs": 10,
    "context_sigmas": [1.0, 2.0, 4.0, 8.0, 16.0, 24.0, 32.0],
    "n_band_groups": 24,
    "neighbour_weight": 1.25,
    "eps": 1e-12,
    "nan_fill": 0.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 22.0, "gamma": "scale"}

LABELING = "region"


def _smooth(img, s):
    if s <= 0:
        return img.astype(np.float64)
    if img.ndim == 2:
        return ndi.gaussian_filter(img.astype(np.float64), sigma=s)
    return ndi.gaussian_filter(img.astype(np.float64), sigma=(s, s, 0))


def _band_groups(bands, g):
    B = bands.shape[2]
    g = max(1, min(int(g), B))
    idx = np.array_split(np.arange(B), g)
    out = np.empty(bands.shape[:2] + (len(idx),), dtype=np.float64)
    for j, ii in enumerate(idx):
        out[:, :, j] = bands[:, :, ii].mean(axis=2)
    return out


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
    ctx_mean = np.asarray(lib.region_mean(regions, ctx_img), dtype=np.float64)

    pc_mean = ctx_mean[:, :k]
    pc_std = np.asarray(lib.region_std(regions, pcs), dtype=np.float64)
    local = np.hstack([pc_mean, pc_std])
    nb = np.asarray(lib.neighbour_mean(regions, local), dtype=np.float64)
    nb = np.nan_to_num(nb) * float(params["neighbour_weight"])

    grp = _band_groups(ctx.bands.astype(np.float64), params["n_band_groups"])
    spec = np.asarray(lib.region_mean(regions, grp), dtype=np.float64)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)

    F = np.hstack([
        ctx_mean[rows],
        nb[rows],
        spec[rows],
        pc_std[rows],
        size[rows],
    ])
    fill = params["nan_fill"]
    return np.nan_to_num(F, nan=fill, posinf=fill, neginf=fill).astype(np.float64)
