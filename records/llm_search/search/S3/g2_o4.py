import numpy as np

DESCRIPTION = "Spectral-superpixel MRG: SLIC superpixels built on the leading principal components are the growth units, seed-referenced growth runs in the 10-D standardised PC space with a relaxed orientation test, and regions are described by their spectral mean, spread, size and neighbourhood context for an RBF SVM."

PARAMS = {
    "slic_pcs": 5,            # number of PCs used to build superpixels
    "sp_size": 10,            # target superpixel size in pixels
    "compactness": 0.1,
    "sigma": 0.5,
    "grow_pcs": 10,           # number of PCs used as growth space
    "T_I": 0.32,              # RMS distance to seed in standardised PC space
    "T_O": 60.0,              # orientation tolerance in degrees
    "grid": 2,
    "nbins": 64,
    "feat_pcs": 10,
    "neigh_weight": 1.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 30.0, "gamma": "0.7*scale"}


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
    mean_pc = lib.region_mean(regions, X)
    std_pc = lib.region_std(regions, X)
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)
    mean_v = lib.region_mean(regions, ctx.V).reshape(len(size), -1)
    base = np.hstack([mean_pc, mean_v])
    neigh = lib.neighbour_mean(regions, base) * float(params["neigh_weight"])
    feats = np.hstack([mean_pc, std_pc, mean_v, size, neigh])
    feats = np.nan_to_num(feats.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    return feats[rows]
