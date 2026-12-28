import numpy as np

DESCRIPTION = "Spatially-embedded graph MRG: Felzenszwalb graph-cut units on the leading PCs are grown seed-referenced in a joint spectral-plus-scaled-coordinate space (so each region stays compact around its seed), seeded from a local spectral-coherence image and oriented by the doubled-angle multichannel structure tensor, and regions are described by mean spectrum, spectral-shape derivatives, PC spread, neighbour context and centroid position for an RBF SVM."

PARAMS = {
    "fz_pcs": 3,            # PCs used to build Felzenszwalb units
    "fz_scale": 4.0,        # Felzenszwalb scale (small -> small units)
    "fz_sigma": 0.5,
    "fz_min_size": 6,
    "space_pcs": 10,        # PCs in the growth space
    "coord_len": 12.0,      # pixels per unit of coordinate distance
    "coord_weight": 1.0,    # weight of the coordinate channels
    "T_I": 0.36,            # RMS distance to seed in joint space
    "T_O": 60.0,            # orientation tolerance (degrees, doubled-angle)
    "grid": 2,
    "nbins": 64,
    "coh_size": 5,          # window for local spectral coherence
    "coh_pcs": 10,
    "st_sigma": 1.5,        # structure tensor integration scale
    "feat_pcs": 10,
    "n_deriv_bands": 30,    # subsampled bands for the spectral derivative
    "pos_weight": 1.0,      # weight of centroid features
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 30.0, "gamma": "scale"}


def _norm01(img, eps):
    lo = float(np.min(img))
    hi = float(np.max(img))
    return (img - lo) / max(hi - lo, eps)


def _felzenszwalb_units(X, scale, sigma, min_size, eps):
    from skimage.segmentation import felzenszwalb, relabel_sequential
    Y = np.empty(X.shape, dtype=np.float64)
    for c in range(X.shape[2]):
        Y[:, :, c] = _norm01(X[:, :, c].astype(np.float64), eps)
    try:
        lab = felzenszwalb(Y, scale=scale, sigma=sigma, min_size=min_size, channel_axis=-1)
    except TypeError:
        lab = felzenszwalb(Y, scale=scale, sigma=sigma, min_size=min_size, multichannel=True)
    lab = np.asarray(lab, dtype=np.int64)
    lab, _, _ = relabel_sequential(lab + 1)
    lab = lab - lab.min()
    return lab.astype(np.int64)


def _coherence(X, size, eps):
    from scipy.ndimage import uniform_filter
    var = np.zeros(X.shape[:2], dtype=np.float64)
    for c in range(X.shape[2]):
        ch = X[:, :, c].astype(np.float64)
        m = uniform_filter(ch, size=size)
        m2 = uniform_filter(ch * ch, size=size)
        var += np.maximum(m2 - m * m, 0.0)
    return 1.0 - _norm01(np.sqrt(var), eps)


def _structure_orientation(X, sigma):
    from scipy.ndimage import gaussian_filter, sobel
    H, W = X.shape[:2]
    jxx = np.zeros((H, W), dtype=np.float64)
    jyy = np.zeros((H, W), dtype=np.float64)
    jxy = np.zeros((H, W), dtype=np.float64)
    for c in range(X.shape[2]):
        ch = X[:, :, c].astype(np.float64)
        gx = sobel(ch, axis=1)
        gy = sobel(ch, axis=0)
        jxx += gx * gx
        jyy += gy * gy
        jxy += gx * gy
    jxx = gaussian_filter(jxx, sigma)
    jyy = gaussian_filter(jyy, sigma)
    jxy = gaussian_filter(jxy, sigma)
    ang = np.degrees(np.arctan2(2.0 * jxy, jxx - jyy))  # doubled angle, (-180, 180]
    return np.mod(ang + 360.0, 360.0)


def segment(ctx, params):
    eps = float(params["eps"])
    H, W = ctx.H, ctx.W

    units = _felzenszwalb_units(ctx.pcs[:, :, :int(params["fz_pcs"])],
                                float(params["fz_scale"]), float(params["fz_sigma"]),
                                int(params["fz_min_size"]), eps)

    k = int(params["space_pcs"])
    spec = np.asarray(ctx.pcs[:, :, :k], dtype=np.float64)
    L = float(params["coord_len"])
    wc = float(params["coord_weight"])
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    coords = np.stack([rr / L * wc, cc / L * wc], axis=2)
    space = np.ascontiguousarray(np.concatenate([spec, coords], axis=2))

    seed = _coherence(ctx.pcs[:, :, :int(params["coh_pcs"])], int(params["coh_size"]), eps)
    orient = _structure_orientation(spec, float(params["st_sigma"]))

    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    H, W = ctx.H, ctx.W
    X = np.ascontiguousarray(ctx.pcs[:, :, :int(params["feat_pcs"])], dtype=np.float64)

    mean_pc = np.asarray(lib.region_mean(regions, X), dtype=float)
    n = mean_pc.shape[0]
    std_pc = np.asarray(lib.region_std(regions, X), dtype=float).reshape(n, -1)
    mean_bands = np.asarray(lib.region_mean(regions, ctx.bands), dtype=float).reshape(n, -1)

    B = mean_bands.shape[1]
    nd = max(2, min(int(params["n_deriv_bands"]), B))
    idx = np.unique(np.linspace(0, B - 1, nd).round().astype(int))
    sub = mean_bands[:, idx]
    deriv = np.diff(sub, axis=1) if sub.shape[1] > 1 else np.zeros((n, 1))

    nb = np.asarray(lib.neighbour_mean(regions, mean_pc), dtype=float).reshape(n, -1)
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)

    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    pos_img = np.stack([rr / max(H - 1, 1), cc / max(W - 1, 1)], axis=2)
    pos = np.asarray(lib.region_mean(regions, pos_img), dtype=float).reshape(n, -1) * float(params["pos_weight"])

    feats = np.hstack([mean_bands, deriv, mean_pc, std_pc, nb, size, pos])
    feats = np.nan_to_num(feats.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return feats[rows]
