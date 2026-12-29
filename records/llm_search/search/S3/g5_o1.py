import numpy as np

DESCRIPTION = "Spectral-angle MRG on graph-based (Felzenszwalb) units: units are grown seed-referenced in a direction space of unit-normalised whitened PC spectra (so the RMS-to-seed test acts as a spectral-angle test, with a weak brightness channel), seeded from a local spectral-coherence image (length of the mean resultant of neighbouring spectral directions) and oriented by the multichannel Di Zenzo structure-tensor orientation, and regions are described by spectral shape (mean spectrum, direction, spectral derivative) plus a multiscale spatial-context hierarchy for an RBF SVM."

PARAMS = {
    "fz_pcs": 5,              # PCs used to build the Felzenszwalb units
    "fz_scale": 0.5,          # initial Felzenszwalb scale
    "fz_sigma": 0.5,          # Felzenszwalb pre-smoothing
    "fz_min_size": 5,         # minimum unit size in pixels
    "fz_target_size": 11,     # wanted mean unit size in pixels
    "fz_tolerance": 1.4,      # accept if mean unit size <= target * tolerance
    "fz_shrink": 0.5,         # scale multiplier when units are too large
    "fz_tries": 6,            # maximum Felzenszwalb attempts
    "dir_pcs": 8,             # PCs used for the spectral direction
    "dir_sigma": 0.7,         # pre-smoothing of PCs before normalising
    "mag_weight": 0.35,       # weight of the brightness (norm) channel in the growth space
    "T_I": 0.30,              # RMS distance to seed (about 2*sin(angle/2))
    "T_O": 45.0,              # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "coh_win": 3,             # window of the coherence (mean resultant) image
    "coh_sigma": 1.5,         # smoothing of the coherence seed image
    "st_pcs": 5,              # PCs used in the structure tensor
    "st_grad_sigma": 0.8,     # derivative scale of the structure tensor
    "st_int_sigma": 2.0,      # integration scale of the structure tensor
    "feat_pcs": 10,
    "ctx_sigma1": 2.0,        # multiscale PC context scales
    "ctx_sigma2": 5.0,
    "ctx_sigma3": 10.0,
    "ctx_sigma4": 16.0,
    "band_ctx_sigma": 2.5,    # full-band context scales
    "band_ctx_sigma2": 6.0,
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 30.0, "gamma": "scale"}


def _norm01(img, eps):
    lo = float(np.min(img))
    hi = float(np.max(img))
    return (img - lo) / max(hi - lo, eps)


def _smooth_stack(X, sigma):
    from scipy.ndimage import gaussian_filter
    X = np.asarray(X, dtype=np.float64)
    out = np.empty(X.shape, dtype=np.float64)
    for c in range(X.shape[2]):
        out[:, :, c] = gaussian_filter(X[:, :, c], sigma=sigma)
    return out


def _relabel(lab):
    _, inv = np.unique(np.asarray(lab).ravel(), return_inverse=True)
    return inv.reshape(lab.shape).astype(np.int64)


def _felzenszwalb_units(ctx, params):
    from skimage.segmentation import felzenszwalb
    eps = float(params["eps"])
    k = int(params["fz_pcs"])
    X = np.asarray(ctx.pcs[:, :, :k], dtype=np.float64)
    Xn = np.empty(X.shape, dtype=np.float64)
    for c in range(k):
        Xn[:, :, c] = _norm01(X[:, :, c], eps)
    H, W = Xn.shape[:2]
    target = float(params["fz_target_size"])
    tol = float(params["fz_tolerance"])
    scale = float(params["fz_scale"])
    best = None
    best_gap = None
    for _ in range(int(params["fz_tries"])):
        try:
            lab = felzenszwalb(Xn, scale=scale, sigma=float(params["fz_sigma"]),
                               min_size=int(params["fz_min_size"]), channel_axis=-1)
        except TypeError:
            lab = felzenszwalb(Xn, scale=scale, sigma=float(params["fz_sigma"]),
                               min_size=int(params["fz_min_size"]), multichannel=True)
        lab = _relabel(lab)
        n = int(lab.max()) + 1
        mean_size = H * W / float(max(n, 1))
        gap = abs(np.log(mean_size / target))
        if best is None or gap < best_gap:
            best, best_gap = lab, gap
        if mean_size <= target * tol:
            break
        scale *= float(params["fz_shrink"])
    if best is None or int(best.max()) + 1 < 2:
        best = np.asarray(ctx.lib.superpixels(Xn, size=int(target), compactness=0.1, sigma=0.5),
                          dtype=np.int64)
    return best


def _direction(ctx, params):
    eps = float(params["eps"])
    k = int(params["dir_pcs"])
    P = np.asarray(ctx.pcs[:, :, :k], dtype=np.float64)
    s = float(params["dir_sigma"])
    if s > 0:
        P = _smooth_stack(P, s)
    nrm = np.sqrt(np.sum(P * P, axis=2))
    U = P / np.maximum(nrm, eps)[:, :, None]
    return U, nrm


def _structure_orientation(X, gsig, isig):
    from scipy.ndimage import gaussian_filter
    Jxx = np.zeros(X.shape[:2], dtype=np.float64)
    Jyy = np.zeros(X.shape[:2], dtype=np.float64)
    Jxy = np.zeros(X.shape[:2], dtype=np.float64)
    for c in range(X.shape[2]):
        ch = np.asarray(X[:, :, c], dtype=np.float64)
        gx = gaussian_filter(ch, sigma=gsig, order=(0, 1))
        gy = gaussian_filter(ch, sigma=gsig, order=(1, 0))
        Jxx += gx * gx
        Jyy += gy * gy
        Jxy += gx * gy
    Jxx = gaussian_filter(Jxx, sigma=isig)
    Jyy = gaussian_filter(Jyy, sigma=isig)
    Jxy = gaussian_filter(Jxy, sigma=isig)
    theta = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy)   # dominant gradient direction
    return np.degrees(theta)


def segment(ctx, params):
    from scipy.ndimage import gaussian_filter, uniform_filter
    eps = float(params["eps"])

    units = _felzenszwalb_units(ctx, params)

    U, nrm = _direction(ctx, params)
    k = U.shape[2]
    d = k + 1
    # scale so that the RMS over channels equals the chord distance between directions
    alpha = np.sqrt(float(d))
    lognrm = np.log1p(nrm)
    mag = (lognrm - float(np.mean(lognrm))) / max(float(np.std(lognrm)), eps)
    space = np.concatenate([U * alpha, (mag * float(params["mag_weight"]) * alpha / np.sqrt(float(d)))[:, :, None]],
                           axis=2)
    space = np.ascontiguousarray(space, dtype=np.float64)

    # local spectral coherence: length of mean resultant of neighbouring directions
    w = int(params["coh_win"])
    R = np.zeros(U.shape[:2], dtype=np.float64)
    for c in range(k):
        m = uniform_filter(U[:, :, c], size=w)
        R += m * m
    coh = np.sqrt(R)
    coh = _norm01(gaussian_filter(coh, sigma=float(params["coh_sigma"])), eps)

    sp = int(params["st_pcs"])
    orient = _structure_orientation(np.asarray(ctx.pcs[:, :, :sp], dtype=np.float64),
                                    float(params["st_grad_sigma"]), float(params["st_int_sigma"]))

    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=coh, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    eps = float(params["eps"])
    k = int(params["feat_pcs"])
    pcs = np.ascontiguousarray(ctx.pcs[:, :, :k], dtype=np.float64)
    bands = np.asarray(ctx.bands, dtype=np.float64)

    mean_pc = np.asarray(lib.region_mean(regions, pcs), dtype=float)
    n = mean_pc.shape[0]
    std_pc = np.asarray(lib.region_std(regions, pcs), dtype=float).reshape(n, -1)
    mean_bands = np.asarray(lib.region_mean(regions, bands), dtype=float).reshape(n, -1)

    # spectral shape: region direction and spectral derivative of the mean spectrum
    U, _ = _direction(ctx, params)
    mean_dir = np.asarray(lib.region_mean(regions, U), dtype=float).reshape(n, -1)
    dlen = np.sqrt(np.sum(mean_dir * mean_dir, axis=1, keepdims=True))
    dir_coh = dlen
    mean_dir = mean_dir / np.maximum(dlen, eps)
    deriv = np.diff(mean_bands, axis=1) if mean_bands.shape[1] > 1 else np.zeros((n, 1))

    band_ctx = np.asarray(lib.region_mean(
        regions, _smooth_stack(bands, float(params["band_ctx_sigma"]))), dtype=float).reshape(n, -1)
    band_ctx2 = np.asarray(lib.region_mean(
        regions, _smooth_stack(bands, float(params["band_ctx_sigma2"]))), dtype=float).reshape(n, -1)

    ctxs = []
    for key in ("ctx_sigma1", "ctx_sigma2", "ctx_sigma3", "ctx_sigma4"):
        ctxs.append(np.asarray(lib.region_mean(
            regions, _smooth_stack(pcs, float(params[key]))), dtype=float).reshape(n, -1))

    base = np.hstack([mean_pc, mean_dir])
    nb1 = np.asarray(lib.neighbour_mean(regions, base), dtype=float).reshape(n, -1)
    nb2 = np.asarray(lib.neighbour_mean(regions, nb1), dtype=float).reshape(n, -1)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)

    feats = np.hstack([
        mean_bands, deriv, band_ctx, band_ctx2,
        mean_pc, std_pc, mean_dir, dir_coh,
        ctxs[0], ctxs[1], ctxs[2], ctxs[3],
        nb1, nb2, size,
    ])
    feats = np.nan_to_num(feats.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return feats[rows]
