import numpy as np

DESCRIPTION = "Combined superpixel MRG: compact-ish SLIC superpixels on the leading PCs are grown seed-referenced in full 10-PC space with Parent 2's loose orientation test and 2x2 grid, and each region is described by mean spectrum, PC mean/std, weighted neighbourhood PC mean and std context and log size for an RBF SVM."

PARAMS = {
    "sp_pcs": 5,             # PCs used to build superpixels
    "sp_size": 10,           # target superpixel size in pixels (between parents' 6 and 12)
    "sp_compactness": 0.2,   # between parents' 0.5 and 0.1
    "sp_sigma": 0.5,
    "grow_pcs": 10,          # PCs forming the growth space
    "pc_weight": 1.0,
    "T_I": 0.35,             # RMS distance threshold in standardised-PC units
    "T_O": 60.0,             # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "ctx_weight": 1.0,       # scale of neighbourhood-mean context features
    "ctx_std_weight": 0.5,   # scale of neighbourhood-std context features
}

CLASSIFIER = {"kernel": "rbf", "C": 100.0, "gamma": "scale"}

LABELING = "region"


def segment(ctx, params):
    lib = ctx.lib
    k_sp = int(params["sp_pcs"])
    k_g = int(params["grow_pcs"])
    sp_img = np.ascontiguousarray(ctx.pcs[:, :, :k_sp], dtype=np.float64)
    units = lib.superpixels(sp_img, size=int(params["sp_size"]),
                            compactness=float(params["sp_compactness"]),
                            sigma=float(params["sp_sigma"]))
    space = np.ascontiguousarray(ctx.pcs[:, :, :k_g] * float(params["pc_weight"]),
                                 dtype=np.float64)
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    band_mean = np.nan_to_num(np.asarray(lib.region_mean(regions, ctx.bands), dtype=np.float64))
    pc_mean = np.nan_to_num(np.asarray(lib.region_mean(regions, ctx.pcs), dtype=np.float64))
    pc_std = np.nan_to_num(np.asarray(lib.region_std(regions, ctx.pcs), dtype=np.float64))
    nb_mean = np.nan_to_num(np.asarray(lib.neighbour_mean(regions, pc_mean), dtype=np.float64))
    nb_std = np.nan_to_num(np.asarray(lib.neighbour_mean(regions, pc_std), dtype=np.float64))
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)
    feats = np.hstack([
        band_mean[rows],
        pc_mean[rows],
        pc_std[rows],
        float(params["ctx_weight"]) * nb_mean[rows],
        float(params["ctx_std_weight"]) * nb_std[rows],
        size[rows],
    ])
    return np.nan_to_num(feats.astype(np.float64))
