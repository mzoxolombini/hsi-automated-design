import numpy as np
from scipy import ndimage

DESCRIPTION = "Superpixel MRG with multi-scale spatial context descriptors: SLIC superpixels on leading PCs are grown seed-referenced in 10-PC space (V histogram seeds, loose orientation test, 2x2 grid), and each region is described by its mean spectrum, PC mean/std, one- and two-ring neighbour PC means, and region means of Gaussian-smoothed PCs at two scales so that unseen regions are classified from their wider spatial neighbourhood, by an RBF SVM."

PARAMS = {
    "sp_size": 12,          # target superpixel size in pixels
    "sp_compactness": 0.1,
    "sp_sigma": 0.5,
    "sp_pcs": 5,            # number of PCs used to build superpixels
    "T_I": 0.35,            # RMS distance threshold in standardised 10-PC space
    "T_O": 60.0,            # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "pc_weight": 1.0,
    "ctx_sigma_1": 2.0,     # Gaussian scale (pixels) of first context feature
    "ctx_sigma_2": 5.0,     # Gaussian scale (pixels) of second context feature
    "ctx_weight": 1.0,      # multiplier applied to context features
}

CLASSIFIER = {"kernel": "rbf", "C": 100.0, "gamma": "scale"}

LABELING = "region"


def segment(ctx, params):
    lib = ctx.lib
    k = int(params["sp_pcs"])
    units = lib.superpixels(ctx.pcs[..., :k], size=int(params["sp_size"]),
                            compactness=params["sp_compactness"], sigma=params["sp_sigma"])
    space = ctx.pcs * params["pc_weight"]
    return ctx.grow(space, units=units, T_I=params["T_I"], T_O=params["T_O"],
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def _smooth_pcs(pcs, sigma):
    out = np.empty_like(pcs, dtype=float)
    for c in range(pcs.shape[2]):
        out[..., c] = ndimage.gaussian_filter(pcs[..., c].astype(float), sigma=sigma, mode="reflect")
    return out


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    w = float(params["ctx_weight"])
    mean_bands = lib.region_mean(regions, ctx.bands)
    mean_pcs = lib.region_mean(regions, ctx.pcs)
    std_pcs = lib.region_std(regions, ctx.pcs)
    nb1 = lib.neighbour_mean(regions, mean_pcs)
    nb2 = lib.neighbour_mean(regions, nb1)
    sm1 = lib.region_mean(regions, _smooth_pcs(ctx.pcs, float(params["ctx_sigma_1"])))
    sm2 = lib.region_mean(regions, _smooth_pcs(ctx.pcs, float(params["ctx_sigma_2"])))
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)
    feats = np.hstack([mean_bands[rows], mean_pcs[rows], std_pcs[rows],
                       w * nb1[rows], w * nb2[rows], w * sm1[rows], w * sm2[rows],
                       size[rows]])
    return np.nan_to_num(feats.astype(float))
