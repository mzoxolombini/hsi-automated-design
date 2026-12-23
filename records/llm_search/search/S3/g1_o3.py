import numpy as np

DESCRIPTION = "Superpixel MRG: seed-referenced region growing over compact SLIC superpixels in the first five principal components (histogram-frequency seeds on V, relaxed orientation test, 2x2 grid) so regions stay spectrally pure but grow beyond single pixels, described by mean spectrum, PC mean/std, log size and neighbour context, classified with an RBF SVM."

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


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    k = int(params["n_pc_feat"])
    pcs = ctx.pcs[:, :, :k]
    rows = np.asarray(rows)
    mean_bands = lib.region_mean(regions, ctx.bands)
    mean_pcs = lib.region_mean(regions, pcs)
    std_pcs = lib.region_std(regions, pcs)
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)
    nb_pcs = lib.neighbour_mean(regions, mean_pcs)
    parts = [mean_bands[rows], mean_pcs[rows], std_pcs[rows], size[rows], nb_pcs[rows]]
    out = np.hstack([np.asarray(p, dtype=float).reshape(len(rows), -1) for p in parts])
    return np.nan_to_num(out)
