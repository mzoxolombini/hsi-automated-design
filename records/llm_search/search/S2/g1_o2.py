import numpy as np
from scipy import ndimage as ndi

DESCRIPTION = "Spectral-context MRG: seed-referenced growth on lightly smoothed ten-PC vectors (seeds and orientation from smoothed PC1), with each region described by its mean over a multi-scale Gaussian pyramid of the principal components plus its mean spectrum and PC spread, classified by an RBF SVM."

PARAMS = {
    "grow_sigma": 1.0,
    "T_I": 0.35,
    "T_O": 20.0,
    "grid": 3,
    "nbins": 256,
    "n_pcs": 10,
    "context_sigmas": [1.0, 2.0, 4.0, 8.0],
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 10.0, "gamma": "scale"}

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
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    stack = [pcs]
    for s in params["context_sigmas"]:
        stack.append(_smooth(pcs, s))
    ctx_img = np.concatenate(stack, axis=2)
    parts = [
        lib.region_mean(regions, ctx_img)[rows],
        lib.region_mean(regions, ctx.bands)[rows],
        lib.region_std(regions, pcs)[rows],
        np.log1p(lib.region_size(regions).astype(np.float64))[rows][:, None],
    ]
    return np.hstack(parts).astype(np.float64)
