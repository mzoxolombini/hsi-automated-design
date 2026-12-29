import numpy as np

DESCRIPTION = "Spectral-superpixel MRG: build small compact SLIC superpixels on the leading principal components, then run seed-referenced MRG growth over those superpixels in a 5-PC spectral space, and describe each region by its PC mean/std, its neighbourhood PC context and its mean spectrum for an RBF SVM."

PARAMS = {
    "sp_pcs": 3,            # PCs used to build superpixels
    "sp_size": 6,           # target superpixel size in pixels
    "sp_compactness": 0.5,
    "sp_sigma": 0.0,
    "grow_pcs": 5,          # PCs forming the growth space
    "T_I": 0.35,            # RMS distance threshold in standardised-PC units
    "T_O": 10.0,
    "grid": 3,
    "nbins": 256,
    "ctx_weight": 1.0,      # scale of neighbourhood-context features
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
    space = np.ascontiguousarray(ctx.pcs[:, :, :k_g], dtype=np.float64)
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    pc_mean = np.asarray(lib.region_mean(regions, ctx.pcs), dtype=np.float64)
    pc_std = np.asarray(lib.region_std(regions, ctx.pcs), dtype=np.float64)
    pc_std = np.nan_to_num(pc_std)
    ctx_mean = np.asarray(lib.neighbour_mean(regions, pc_mean), dtype=np.float64)
    ctx_mean = np.nan_to_num(ctx_mean)
    band_mean = np.asarray(lib.region_mean(regions, ctx.bands), dtype=np.float64)
    size = np.asarray(lib.region_size(regions), dtype=np.float64).reshape(-1, 1)
    feats = np.hstack([
        pc_mean[rows],
        pc_std[rows],
        float(params["ctx_weight"]) * ctx_mean[rows],
        band_mean[rows],
        np.log1p(size[rows]),
    ])
    return np.nan_to_num(feats)
