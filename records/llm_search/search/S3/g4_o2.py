import numpy as np

DESCRIPTION = "Edge-aware multiscale MRG merging both parents: growth units are compact watershed basins of the multichannel PC gradient, seeds come from a local-homogeneity image, seed-referenced growth runs in a joint raw-plus-smoothed PC space with structure-image orientation at an intermediate orientation tolerance, and regions are described by full-band and PC spectra, spread, HSV value, multiscale Gaussian context and neighbourhood context of spectra and value for an RBF SVM with an intermediate kernel width."

PARAMS = {
    "grad_pcs": 10,          # PCs used for the spectral gradient
    "grad_sigma": 0.7,       # pre-smoothing before the gradient
    "unit_size": 9,          # target watershed basin size in pixels
    "ws_compactness": 0.01,  # compactness of the watershed basins
    "space_pcs": 10,         # PCs used in the growth space
    "space_sigma": 1.5,      # smoothing for the context half of the growth space
    "context_weight": 0.7,   # weight of the smoothed half in the growth space
    "T_I": 0.33,             # RMS distance to seed
    "T_O": 47.5,             # orientation tolerance (degrees), between parents
    "grid": 2,
    "nbins": 64,
    "homog_sigma": 2.0,      # smoothing of gradient for the homogeneity seed image
    "orient_sigma": 1.0,     # smoothing of the structure image before orientation
    "feat_pcs": 10,
    "ctx_sigma1": 2.0,       # multiscale context scales for features
    "ctx_sigma2": 5.0,
    "neigh_weight": 1.0,     # weight of neighbourhood-context features
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 30.0, "gamma": "0.92*scale"}

LABELING = "region"


def _norm01(img, eps):
    lo = float(np.min(img))
    hi = float(np.max(img))
    return (img - lo) / max(hi - lo, eps)


def _smooth_stack(X, sigma):
    from scipy.ndimage import gaussian_filter
    out = np.empty(X.shape, dtype=np.float64)
    for c in range(X.shape[2]):
        out[:, :, c] = gaussian_filter(X[:, :, c].astype(np.float64), sigma=sigma)
    return out


def _spectral_gradient(X, sigma):
    from scipy.ndimage import gaussian_filter, sobel
    g = np.zeros(X.shape[:2], dtype=np.float64)
    for c in range(X.shape[2]):
        ch = X[:, :, c].astype(np.float64)
        if sigma > 0:
            ch = gaussian_filter(ch, sigma=sigma)
        gx = sobel(ch, axis=1)
        gy = sobel(ch, axis=0)
        g += gx * gx + gy * gy
    return np.sqrt(g)


def _watershed_units(grad, size, compactness):
    from skimage.segmentation import watershed, relabel_sequential
    H, W = grad.shape
    n_markers = max(1, int(round(H * W / float(max(size, 1)))))
    lab = watershed(grad, markers=n_markers, compactness=compactness)
    lab = np.asarray(lab, dtype=np.int64)
    lab, _, _ = relabel_sequential(lab)
    lab = lab - lab.min()
    return lab.astype(np.int64)


def segment(ctx, params):
    from scipy.ndimage import gaussian_filter
    lib = ctx.lib
    eps = float(params["eps"])

    gk = int(params["grad_pcs"])
    grad = _spectral_gradient(ctx.pcs[:, :, :gk], float(params["grad_sigma"]))
    grad_n = _norm01(grad, eps)

    units = _watershed_units(grad_n, int(params["unit_size"]),
                             float(params["ws_compactness"]))

    k = int(params["space_pcs"])
    raw = np.ascontiguousarray(ctx.pcs[:, :, :k], dtype=np.float64)
    smooth = _smooth_stack(raw, float(params["space_sigma"])) * float(params["context_weight"])
    space = np.ascontiguousarray(np.concatenate([raw, smooth], axis=2))

    homog = 1.0 - _norm01(gaussian_filter(grad_n, sigma=float(params["homog_sigma"])), eps)

    struct = gaussian_filter(_norm01(ctx.pcs[:, :, 0].astype(np.float64), eps),
                             sigma=float(params["orient_sigma"]))
    orient = lib.orientation(struct)

    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=homog, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    k = int(params["feat_pcs"])
    pcs = np.ascontiguousarray(ctx.pcs[:, :, :k], dtype=np.float64)

    mean_pc = np.asarray(lib.region_mean(regions, pcs), dtype=float)
    n = mean_pc.shape[0]
    std_pc = np.asarray(lib.region_std(regions, pcs), dtype=float)
    mean_bands = np.asarray(lib.region_mean(regions, ctx.bands), dtype=float)
    mean_v = np.asarray(lib.region_mean(regions, ctx.V.astype(np.float64)), dtype=float).reshape(n, -1)

    ctx1 = np.asarray(lib.region_mean(regions, _smooth_stack(pcs, float(params["ctx_sigma1"]))), dtype=float)
    ctx2 = np.asarray(lib.region_mean(regions, _smooth_stack(pcs, float(params["ctx_sigma2"]))), dtype=float)

    base = np.hstack([mean_pc, mean_v])
    nb = np.asarray(lib.neighbour_mean(regions, base), dtype=float) * float(params["neigh_weight"])
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)

    feats = np.hstack([
        mean_bands[rows],
        mean_pc[rows],
        std_pc[rows],
        mean_v[rows],
        ctx1[rows],
        ctx2[rows],
        nb[rows],
        size[rows],
    ])
    return np.nan_to_num(feats.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
