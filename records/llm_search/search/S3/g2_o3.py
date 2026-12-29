import numpy as np
from scipy.ndimage import gaussian_filter

DESCRIPTION = "Superpixel MRG with multi-scale spatial context: seed-referenced region growing over compact SLIC superpixels in the first five principal components (histogram-frequency seeds on V, relaxed orientation test, 2x2 grid), with each region described by its mean spectrum, PC mean/std, log size, neighbour context and the region means of Gaussian-smoothed principal components at two scales, so that unseen regions in noisy, fragmented scenes are classified from their spatial neighbourhood as well as their own spectrum by an RBF SVM."

PARAMS = {
    "sp_size": 12,
    "sp_compactness": 0.5,
    "sp_sigma": 0.0,
    "sp_channels": 3,
    "space_channels": 5,
    "T_I": 0.35,
    "T_O": 35.0,
    "grid": 2,
    "nbins": 64,
    "n_pc_feat": 10,
    "ctx_sigma_1": 2.0,
    "ctx_sigma_2": 5.0,
    "ctx_weight": 1.0,
    "nb_weight": 1.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 10.0, "gamma": "0.5*scale"}

LABELING = "region"


def segment(ctx, params):
    lib = ctx.lib
    sp_img = ctx.pcs[:, :, :int(params["sp_channels"])]
    units = lib.superpixels(sp_img, size=int(params["sp_size"]),
                            compactness=float(params["sp_compactness"]),
                            sigma=float(params["sp_sigma"]))
    space = ctx.pcs[:, :, :int(params["space_channels"])]
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def _smooth(img, sigma):
    out = np.empty_like(img, dtype=float)
    for c in range(img.shape[2]):
        out[:, :, c] = gaussian_filter(img[:, :, c].astype(float), sigma=sigma, mode="reflect")
    return out


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    k = int(params["n_pc_feat"])
    pcs = np.asarray(ctx.pcs[:, :, :k], dtype=float)
    rows = np.asarray(rows)
    w_ctx = float(params["ctx_weight"])
    w_nb = float(params["nb_weight"])

    mean_bands = lib.region_mean(regions, ctx.bands)
    mean_pcs = lib.region_mean(regions, pcs)
    std_pcs = lib.region_std(regions, pcs)
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)
    nb_pcs = lib.neighbour_mean(regions, mean_pcs)

    sm1 = _smooth(pcs, float(params["ctx_sigma_1"]))
    sm2 = _smooth(pcs, float(params["ctx_sigma_2"]))
    ctx1 = lib.region_mean(regions, sm1)
    ctx2 = lib.region_mean(regions, sm2)
    nb_ctx1 = lib.neighbour_mean(regions, ctx1)

    parts = [
        mean_bands[rows],
        mean_pcs[rows],
        std_pcs[rows],
        size[rows],
        w_nb * np.asarray(nb_pcs)[rows],
        w_ctx * np.asarray(ctx1)[rows],
        w_ctx * np.asarray(ctx2)[rows],
        w_nb * np.asarray(nb_ctx1)[rows],
    ]
    out = np.hstack([np.asarray(p, dtype=float).reshape(len(rows), -1) for p in parts])
    return np.nan_to_num(out)
