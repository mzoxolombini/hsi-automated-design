import numpy as np

DESCRIPTION = "Edge-aware multiscale MRG (growth on compact watershed basins of the spectral gradient seeded from flat interiors, unchanged) whose region description adds an explicit spatial-location prior (repeated normalised region centroids) and a wide-scale spectral context to the context hierarchy, so that held-out regions on Indian Pines are classified by where they sit and by the field they lie in, not only by their noisy own spectrum."

PARAMS = {
    "grad_pcs": 10,          # PCs used for the spectral gradient
    "grad_sigma": 0.7,       # pre-smoothing before the gradient
    "unit_size": 8,          # target watershed basin size in pixels
    "ws_compactness": 0.01,  # compactness of the watershed basins
    "space_pcs": 10,         # PCs used in the growth space
    "space_sigma": 1.5,      # smoothing for the context half of the growth space
    "context_weight": 0.7,   # weight of the smoothed half in the growth space
    "T_I": 0.27,             # RMS distance to seed
    "T_O": 45.0,             # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "homog_sigma": 2.0,      # smoothing of gradient for the homogeneity seed image
    "orient_sigma": 1.0,     # smoothing of the structure image before orientation
    "feat_pcs": 10,
    "ctx_sigma1": 2.0,       # multiscale PC context scales for features
    "ctx_sigma2": 5.0,
    "ctx_sigma3": 12.0,
    "ctx_sigma4": 24.0,      # wide field-scale PC context
    "band_ctx_sigma": 3.0,   # smoothing of full-band spectra for band context
    "coord_repeat": 14,      # repetitions of the centroid coordinates (weights the location prior)
    "coord_scale": 1.0,      # scale of normalised coordinates before repetition
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 100.0, "gamma": "0.6*scale"}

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
    H, W = regions.shape[:2]

    mean_pc = np.asarray(lib.region_mean(regions, pcs), dtype=float)
    std_pc = np.asarray(lib.region_std(regions, pcs), dtype=float)
    mean_bands = np.asarray(lib.region_mean(regions, ctx.bands), dtype=float)

    # spatial context of the full spectrum: mean of Gaussian-smoothed bands
    band_ctx = np.asarray(lib.region_mean(
        regions, _smooth_stack(np.asarray(ctx.bands), float(params["band_ctx_sigma"]))), dtype=float)

    # four-scale PC context (the widest describes the surrounding field)
    ctx1 = np.asarray(lib.region_mean(regions, _smooth_stack(pcs, float(params["ctx_sigma1"]))), dtype=float)
    ctx2 = np.asarray(lib.region_mean(regions, _smooth_stack(pcs, float(params["ctx_sigma2"]))), dtype=float)
    ctx3 = np.asarray(lib.region_mean(regions, _smooth_stack(pcs, float(params["ctx_sigma3"]))), dtype=float)
    ctx4 = np.asarray(lib.region_mean(regions, _smooth_stack(pcs, float(params["ctx_sigma4"]))), dtype=float)

    # one- and two-hop neighbour spectra
    nb1 = np.asarray(lib.neighbour_mean(regions, mean_pc), dtype=float)
    nb2 = np.asarray(lib.neighbour_mean(regions, nb1), dtype=float)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)

    # spatial-location prior: normalised centroid, repeated to weight it after standardisation
    rr, cc = np.mgrid[0:H, 0:W]
    coords = np.stack([rr / float(max(H - 1, 1)), cc / float(max(W - 1, 1))], axis=2).astype(np.float64)
    cent = np.asarray(lib.region_mean(regions, coords), dtype=float) * float(params["coord_scale"])
    rep = max(1, int(params["coord_repeat"]))
    cent_rep = np.tile(cent, (1, rep))

    feats = np.hstack([
        mean_bands[rows],
        band_ctx[rows],
        mean_pc[rows],
        std_pc[rows],
        ctx1[rows],
        ctx2[rows],
        ctx3[rows],
        ctx4[rows],
        nb1[rows],
        nb2[rows],
        size[rows],
        cent_rep[rows],
    ])
    return np.nan_to_num(feats.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

