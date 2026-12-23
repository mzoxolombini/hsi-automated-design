import numpy as np
from scipy import ndimage

DESCRIPTION = "Superpixel MRG with wider multi-scale spatial context: SLIC superpixels on leading PCs are grown seed-referenced in 10-PC space (histogram-frequency seeds on V, loose orientation test, 2x2 grid), and each region is described by its mean spectrum, PC mean/std, one- and two-hop neighbour PC means, neighbour PC spread, log size and region means of Gaussian-smoothed PCs at four scales (2, 5, 10, 20 px), so that regions unseen in training are classified from their wider spatial neighbourhood by an RBF SVM."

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
    "ctx_sigma_1": 2.0,     # Gaussian scales for spatial-context features
    "ctx_sigma_2": 5.0,
    "ctx_sigma_3": 10.0,
    "ctx_sigma_4": 20.0,
    "ctx_weight": 1.0,      # multiplier on context features
    "far_weight": 0.7,      # multiplier on the widest-scale context feature
    "band_weight": 1.0,     # multiplier on mean-spectrum features
    "nbstd_weight": 0.5,    # multiplier on neighbour PC spread features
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


def _smooth(img, sigma):
    out = np.empty(img.shape, dtype=float)
    for c in range(img.shape[2]):
        out[..., c] = ndimage.gaussian_filter(img[..., c].astype(float), sigma=sigma, mode="reflect")
    return out


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    mean_bands = lib.region_mean(regions, ctx.bands)
    mean_pcs = lib.region_mean(regions, ctx.pcs)
    std_pcs = lib.region_std(regions, ctx.pcs)
    nb_pcs = lib.neighbour_mean(regions, mean_pcs)
    nb2_pcs = lib.neighbour_mean(regions, nb_pcs)
    # spread of neighbouring regions around their mean: sqrt(E[x^2] - E[x]^2)
    nb_sq = lib.neighbour_mean(regions, mean_pcs ** 2)
    nb_std = np.sqrt(np.maximum(nb_sq - nb_pcs ** 2, 0.0))
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)

    cw = float(params["ctx_weight"])
    ctx_feats = []
    for key in ("ctx_sigma_1", "ctx_sigma_2", "ctx_sigma_3"):
        sm = _smooth(ctx.pcs, float(params[key]))
        ctx_feats.append(lib.region_mean(regions, sm)[rows] * cw)
    sm4 = _smooth(ctx.pcs, float(params["ctx_sigma_4"]))
    ctx_feats.append(lib.region_mean(regions, sm4)[rows] * cw * float(params["far_weight"]))

    feats = np.hstack([mean_bands[rows] * float(params["band_weight"]),
                       mean_pcs[rows], std_pcs[rows],
                       nb_pcs[rows], nb2_pcs[rows] * cw,
                       nb_std[rows] * float(params["nbstd_weight"]),
                       size[rows]] + ctx_feats)
    return np.nan_to_num(feats.astype(float))
