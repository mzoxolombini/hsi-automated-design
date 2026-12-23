import numpy as np

DESCRIPTION = "Spectral-superpixel MRG: build small SLIC superpixels on the first ten principal components, grow seed-referenced regions over those superpixels in full PCA space (RMS distance to the seed superpixel) with PC1-histogram seeds and smoothed-PC1 orientation, and describe each region by its spectral mean, PCA spread and the PCA mean of its touching regions for an RBF SVM."

PARAMS = {
    "sp_size": 6,            # target superpixel size in pixels
    "compactness": 0.1,
    "sp_sigma": 0.0,
    "n_pcs_space": 10,       # PCs used as the growth space
    "T_I": 0.22,             # RMS distance threshold in standardised PCA space
    "T_O": 10.0,
    "grid": 3,
    "nbins": 256,
    "orient_sigma": 1.0,     # smoothing of PC1 before taking orientation
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 100.0, "gamma": "scale"}

LABELING = "region"


def _scaled(img, eps):
    lo = float(np.min(img))
    hi = float(np.max(img))
    return (img - lo) / max(hi - lo, eps)


def segment(ctx, params):
    from scipy.ndimage import gaussian_filter
    lib = ctx.lib
    k = int(params["n_pcs_space"])
    space = np.ascontiguousarray(ctx.pcs[:, :, :k], dtype=np.float64)
    units = lib.superpixels(space, size=params["sp_size"],
                            compactness=params["compactness"], sigma=params["sp_sigma"])
    pc1 = _scaled(ctx.pcs[:, :, 0].astype(np.float64), params["eps"])
    pc1_s = gaussian_filter(pc1, sigma=params["orient_sigma"])
    orient = lib.orientation(pc1_s)
    return ctx.grow(space, units=units, T_I=params["T_I"], T_O=params["T_O"],
                    grid=params["grid"], nbins=params["nbins"],
                    seed_value=pc1, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    pc_mean = lib.region_mean(regions, ctx.pcs)
    pc_std = lib.region_std(regions, ctx.pcs)
    band_mean = lib.region_mean(regions, ctx.bands)
    nb_mean = lib.neighbour_mean(regions, pc_mean)
    size = lib.region_size(regions).astype(np.float64)
    log_size = np.log1p(size)[:, None]
    feats = np.hstack([
        band_mean[rows],
        pc_mean[rows],
        pc_std[rows],
        np.asarray(nb_mean)[rows],
        log_size[rows],
    ])
    return np.nan_to_num(feats.astype(np.float64))
