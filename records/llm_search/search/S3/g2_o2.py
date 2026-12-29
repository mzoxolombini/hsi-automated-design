import numpy as np

DESCRIPTION = "Combined spectral-superpixel MRG: Parent 1's SLIC superpixels on the leading PCs grown seed-referenced in the full 10-D standardised PC space with a relaxed orientation test, described by PC mean and spread, a subsampled mean spectrum from Parent 2, V, log size and neighbourhood context of both PCs and spread, classified by an RBF SVM."

PARAMS = {
    "slic_pcs": 5,            # number of PCs used to build superpixels
    "sp_size": 12,            # target superpixel size in pixels
    "compactness": 0.1,
    "sigma": 0.5,
    "grow_pcs": 10,           # number of PCs used as growth space
    "T_I": 0.35,              # RMS distance to seed in standardised PC space
    "T_O": 45.0,              # orientation tolerance in degrees
    "grid": 2,
    "nbins": 64,
    "feat_pcs": 10,
    "n_band_feat": 20,        # number of evenly spaced spectral bands used as mean-spectrum features
    "neigh_weight": 1.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 10.0, "gamma": "0.5*scale"}


def segment(ctx, params):
    lib = ctx.lib
    k = int(params["slic_pcs"])
    sp = lib.superpixels(ctx.pcs[..., :k], size=int(params["sp_size"]),
                         compactness=float(params["compactness"]),
                         sigma=float(params["sigma"]))
    space = ctx.pcs[..., :int(params["grow_pcs"])]
    return ctx.grow(space, units=sp, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    X = ctx.pcs[..., :int(params["feat_pcs"])]
    mean_pc = np.asarray(lib.region_mean(regions, X), dtype=float)
    n = mean_pc.shape[0]
    std_pc = np.asarray(lib.region_std(regions, X), dtype=float).reshape(n, -1)
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)
    mean_v = np.asarray(lib.region_mean(regions, ctx.V), dtype=float).reshape(n, -1)

    B = ctx.bands.shape[2]
    nb = max(1, min(int(params["n_band_feat"]), B))
    idx = np.unique(np.linspace(0, B - 1, nb).round().astype(int))
    mean_bands = np.asarray(lib.region_mean(regions, ctx.bands[..., idx]), dtype=float).reshape(n, -1)

    base = np.hstack([mean_pc, mean_v])
    neigh = np.asarray(lib.neighbour_mean(regions, base), dtype=float).reshape(n, -1) * float(params["neigh_weight"])
    neigh_std = np.asarray(lib.neighbour_mean(regions, std_pc), dtype=float).reshape(n, -1) * float(params["neigh_weight"])

    feats = np.hstack([mean_pc, std_pc, mean_bands, mean_v, size, neigh, neigh_std])
    feats = np.nan_to_num(feats.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    return feats[rows]
