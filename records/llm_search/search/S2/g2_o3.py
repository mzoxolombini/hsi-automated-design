import numpy as np
from scipy import ndimage

DESCRIPTION = "Superpixel-unit MRG on the 10-PC spectral space (PC1 histogram seeds, PC1 orientation, loose orientation tolerance, 2x2 grid), with regions described by spectral mean, PC spread, size, one- and two-hop neighbourhood context and multi-scale Gaussian-smoothed PC means so that unseen small regions (the weak OA_grp on Indian Pines) are classified from their wider spatial-spectral context by an RBF SVM."

PARAMS = {
    "sp_size": 12,
    "sp_compactness": 0.1,
    "sp_sigma": 0.5,
    "sp_channels": 5,
    "T_I": 0.35,
    "T_O": 45.0,
    "grid": 2,
    "nbins": 128,
    "n_pc_feat": 10,
    "smooth_sigma_1": 2.0,
    "smooth_sigma_2": 5.0,
    "ctx_weight": 1.0,
    "C": 10.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 10.0, "gamma": "scale"}


def _rescale01(x):
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def segment(ctx, params):
    lib = ctx.lib
    k = int(params["sp_channels"])
    img = np.ascontiguousarray(ctx.pcs[:, :, :k].astype(np.float64))
    units = lib.superpixels(img, size=int(params["sp_size"]),
                            compactness=float(params["sp_compactness"]),
                            sigma=float(params["sp_sigma"]))
    seed_value = _rescale01(ctx.pcs[:, :, 0].astype(np.float64))
    orient = lib.orientation(seed_value)
    space = np.ascontiguousarray(ctx.pcs.astype(np.float64))
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed_value, orient=orient, use_orientation=True)


def _smooth(pcs, sigma):
    out = np.empty_like(pcs)
    for c in range(pcs.shape[2]):
        out[:, :, c] = ndimage.gaussian_filter(pcs[:, :, c], sigma=float(sigma), mode="reflect")
    return out


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    npc = int(params["n_pc_feat"])
    w = float(params["ctx_weight"])
    pcs = np.ascontiguousarray(ctx.pcs[:, :, :npc].astype(np.float64))

    mean_bands = lib.region_mean(regions, ctx.bands)
    mean_pcs = lib.region_mean(regions, pcs)
    std_pcs = lib.region_std(regions, pcs)
    nb_pcs = lib.neighbour_mean(regions, mean_pcs)
    nb2_pcs = lib.neighbour_mean(regions, nb_pcs)
    size = lib.region_size(regions).astype(np.float64)
    logsize = np.log1p(size)[:, None]

    sm1 = lib.region_mean(regions, _smooth(pcs, params["smooth_sigma_1"]))
    sm2 = lib.region_mean(regions, _smooth(pcs, params["smooth_sigma_2"]))

    feats = np.hstack([
        mean_bands,
        mean_pcs,
        std_pcs,
        w * nb_pcs,
        w * nb2_pcs,
        w * sm1,
        w * sm2,
        logsize,
    ])[rows]
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats.astype(np.float64)
