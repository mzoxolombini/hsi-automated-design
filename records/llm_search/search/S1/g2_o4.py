import numpy as np

DESCRIPTION = "Spectral-superpixel MRG: grow SLIC superpixels built on the leading principal components, using an RMS distance in a multi-component PCA space to the seed superpixel, seeds from the first-PC histogram and orientation of the first PC, then describe each region by its own spectral statistics plus the mean spectrum of its touching regions for an RBF SVM."

PARAMS = {
    "n_pc_slic": 5,          # principal components used to build superpixels
    "sp_size": 8,            # target superpixel size in pixels
    "compactness": 0.1,      # SLIC compactness on [0,1]-scaled components
    "sigma": 0.0,            # SLIC smoothing
    "n_pc_grow": 6,          # principal components forming the growth space
    "T_I": 0.075,            # RMS distance threshold to the seed (scaled space)
    "T_O": 45.0,             # orientation tolerance in degrees
    "grid": 3,               # grid x grid partition
    "nbins": 64,             # histogram bins for seed ordering
    "clip_lo": 1.0,          # lower percentile for robust scaling
    "clip_hi": 99.0,         # upper percentile for robust scaling
    "size_log_eps": 1.0,     # offset inside log of region size
}

CLASSIFIER = {"kernel": "rbf", "C": 200.0, "gamma": "0.5*scale"}


def _scale01(X, lo, hi):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2:
        X = X[:, :, None]
    out = np.empty_like(X)
    for c in range(X.shape[2]):
        ch = X[:, :, c]
        a, b = np.percentile(ch, lo), np.percentile(ch, hi)
        if b - a < 1e-12:
            out[:, :, c] = 0.0
        else:
            out[:, :, c] = np.clip((ch - a) / (b - a), 0.0, 1.0)
    return out


def segment(ctx, params):
    lib = ctx.lib
    k_s = int(params["n_pc_slic"])
    k_g = int(params["n_pc_grow"])
    pcs = ctx.pcs
    slic_img = _scale01(pcs[:, :, :k_s], params["clip_lo"], params["clip_hi"])
    units = lib.superpixels(slic_img, size=int(params["sp_size"]),
                            compactness=float(params["compactness"]),
                            sigma=float(params["sigma"]))
    space = _scale01(pcs[:, :, :k_g], params["clip_lo"], params["clip_hi"])
    seed_value = space[:, :, 0]
    orient = lib.orientation(seed_value)
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed_value, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    pc_mean = lib.region_mean(regions, ctx.pcs)
    pc_std = lib.region_std(regions, ctx.pcs)
    band_mean = lib.region_mean(regions, ctx.bands)
    nb_mean = lib.neighbour_mean(regions, pc_mean)
    size = np.asarray(lib.region_size(regions), dtype=np.float64)
    logsize = np.log(size + float(params["size_log_eps"]))[:, None]
    feats = np.hstack([
        band_mean[rows],
        pc_mean[rows],
        pc_std[rows],
        nb_mean[rows],
        (pc_mean - nb_mean)[rows],
        logsize[rows],
    ])
    return np.nan_to_num(feats.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
