import numpy as np

DESCRIPTION = "Superpixel MRG: SLIC superpixels on the leading principal components are grown seed-referenced in 10-PC space (histogram-frequency seeds on V, loose orientation test, 2x2 grid) to form larger spectrally pure regions, described by mean spectrum, PC mean/std, neighbour context and log size, classified by an RBF SVM."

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


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    mean_bands = lib.region_mean(regions, ctx.bands)
    mean_pcs = lib.region_mean(regions, ctx.pcs)
    std_pcs = lib.region_std(regions, ctx.pcs)
    nb_pcs = lib.neighbour_mean(regions, mean_pcs)
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)
    feats = np.hstack([mean_bands[rows], mean_pcs[rows], std_pcs[rows],
                       nb_pcs[rows], size[rows]])
    return np.nan_to_num(feats.astype(float))
