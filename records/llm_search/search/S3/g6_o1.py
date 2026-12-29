import numpy as np

DESCRIPTION = "Edge-preserving guided-filter MRG: graph-based (Felzenszwalb) fragments tiled by a fine lattice are grown seed-referenced in a guided-filtered PC space, seeded from local spectral homogeneity and oriented by the structure-tensor orientation, and regions are described by edge-aware (guided-filter) multiscale spectral context, spectral-derivative shape and local-variance texture instead of isotropic Gaussian context."

PARAMS = {
    "fz_pcs": 5,             # PCs used for the graph-based fragments
    "fz_scale": 20.0,        # Felzenszwalb scale (small -> small fragments)
    "fz_sigma": 0.5,         # Felzenszwalb pre-smoothing
    "fz_min_size": 4,        # Felzenszwalb minimum fragment size
    "tile": 5,               # lattice tile size that caps fragment size
    "space_pcs": 10,         # PCs in the growth space
    "gf_radius": 2,          # guided-filter radius of the growth space
    "gf_eps": 0.01,          # guided-filter regularisation
    "raw_weight": 0.6,       # weight of the unfiltered PCs in the growth space
    "T_I": 0.30,             # RMS distance to seed
    "T_O": 45.0,             # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "homog_radius": 2,       # window radius for the local-homogeneity seed image
    "st_sigma": 1.5,         # structure-tensor integration scale
    "feat_pcs": 10,
    "ctx_r1": 2,             # guided-filter context radii for PC features
    "ctx_r2": 5,
    "ctx_r3": 10,
    "ctx_r4": 20,
    "band_ctx_r": 3,         # guided-filter context radius for full-band features
    "tex_pcs": 3,            # PCs used for local-variance texture
    "tex_r1": 2,             # texture window radii
    "tex_r2": 5,
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 40.0, "gamma": "0.7*scale"}


def _norm01(img, eps):
    lo = float(np.min(img))
    hi = float(np.max(img))
    return (img - lo) / max(hi - lo, eps)


def _box(x, r):
    from scipy.ndimage import uniform_filter
    return uniform_filter(x, size=2 * int(r) + 1, mode="reflect")


def _guided_stack(guide, X, r, gf_eps):
    """Grey-guide guided filter applied to every channel of X (edge-preserving smoothing)."""
    I = guide.astype(np.float64)
    mI = _box(I, r)
    varI = _box(I * I, r) - mI * mI
    out = np.empty(X.shape, dtype=np.float32)
    for c in range(X.shape[2]):
        p = X[:, :, c].astype(np.float64)
        mP = _box(p, r)
        cov = _box(I * p, r) - mI * mP
        a = cov / (varI + gf_eps)
        b = mP - a * mI
        out[:, :, c] = (_box(a, r) * I + _box(b, r)).astype(np.float32)
    return out


def _guide(ctx, eps):
    return _norm01(np.asarray(ctx.pcs[:, :, 0], dtype=np.float64), eps)


def _fragments(ctx, params, eps):
    from skimage.segmentation import felzenszwalb
    k = int(params["fz_pcs"])
    X = np.asarray(ctx.pcs[:, :, :k], dtype=np.float64)
    Xn = np.empty(X.shape, dtype=np.float64)
    for c in range(k):
        Xn[:, :, c] = _norm01(X[:, :, c], eps)
    try:
        fz = felzenszwalb(Xn, scale=float(params["fz_scale"]), sigma=float(params["fz_sigma"]),
                          min_size=int(params["fz_min_size"]), channel_axis=-1)
    except TypeError:
        fz = felzenszwalb(Xn, scale=float(params["fz_scale"]), sigma=float(params["fz_sigma"]),
                          min_size=int(params["fz_min_size"]), multichannel=True)
    fz = np.asarray(fz, dtype=np.int64)
    H, W = fz.shape
    t = max(1, int(params["tile"]))
    rr, cc = np.mgrid[0:H, 0:W]
    tiles = (rr // t) * ((W + t - 1) // t) + (cc // t)
    key = fz * (int(tiles.max()) + 1) + tiles
    _, inv = np.unique(key.ravel(), return_inverse=True)
    return inv.reshape(H, W).astype(np.int64)


def _structure_orientation(img, sigma):
    from scipy.ndimage import gaussian_filter, sobel
    gx = sobel(img, axis=1)
    gy = sobel(img, axis=0)
    jxx = gaussian_filter(gx * gx, sigma)
    jyy = gaussian_filter(gy * gy, sigma)
    jxy = gaussian_filter(gx * gy, sigma)
    return np.degrees(0.5 * np.arctan2(2.0 * jxy, jxx - jyy))


def segment(ctx, params):
    eps = float(params["eps"])
    guide = _guide(ctx, eps)

    units = _fragments(ctx, params, eps)

    k = int(params["space_pcs"])
    raw = np.asarray(ctx.pcs[:, :, :k], dtype=np.float64)
    gf = _guided_stack(guide, raw, int(params["gf_radius"]), float(params["gf_eps"])).astype(np.float64)
    space = np.ascontiguousarray(np.concatenate([raw * float(params["raw_weight"]), gf], axis=2))

    # local spectral homogeneity: low windowed variance of the PCs
    r = int(params["homog_radius"])
    var = np.zeros(raw.shape[:2], dtype=np.float64)
    for c in range(k):
        ch = raw[:, :, c]
        m = _box(ch, r)
        var += np.maximum(_box(ch * ch, r) - m * m, 0.0)
    homog = 1.0 - _norm01(np.sqrt(var), eps)

    orient = _structure_orientation(guide, float(params["st_sigma"]))

    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=homog, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    eps = float(params["eps"])
    gf_eps = float(params["gf_eps"])
    guide = _guide(ctx, eps)

    k = int(params["feat_pcs"])
    pcs = np.ascontiguousarray(ctx.pcs[:, :, :k], dtype=np.float64)
    bands = np.asarray(ctx.bands, dtype=np.float32)

    mean_pc = np.asarray(lib.region_mean(regions, pcs), dtype=float)
    n = mean_pc.shape[0]
    std_pc = np.asarray(lib.region_std(regions, pcs), dtype=float).reshape(n, -1)
    mean_bands = np.asarray(lib.region_mean(regions, bands), dtype=float).reshape(n, -1)

    # spectral shape: first derivative of the region spectrum
    if mean_bands.shape[1] > 1:
        dspec = np.diff(mean_bands, axis=1)
    else:
        dspec = np.zeros((n, 1))

    # edge-aware full-band context
    band_ctx = np.asarray(lib.region_mean(
        regions, _guided_stack(guide, bands, int(params["band_ctx_r"]), gf_eps)), dtype=float).reshape(n, -1)

    # edge-aware multiscale PC context
    ctxs = []
    for key in ("ctx_r1", "ctx_r2", "ctx_r3", "ctx_r4"):
        g = _guided_stack(guide, pcs, int(params[key]), gf_eps)
        ctxs.append(np.asarray(lib.region_mean(regions, g), dtype=float).reshape(n, -1))

    # local-variance texture of leading PCs at two window sizes
    tk = int(params["tex_pcs"])
    tex = []
    for key in ("tex_r1", "tex_r2"):
        r = int(params[key])
        for c in range(tk):
            ch = pcs[:, :, c]
            m = _box(ch, r)
            tex.append(np.sqrt(np.maximum(_box(ch * ch, r) - m * m, 0.0)))
    tex = np.stack(tex, axis=2)
    mean_tex = np.asarray(lib.region_mean(regions, tex), dtype=float).reshape(n, -1)

    nb1 = np.asarray(lib.neighbour_mean(regions, mean_pc), dtype=float).reshape(n, -1)
    nb2 = np.asarray(lib.neighbour_mean(regions, nb1), dtype=float).reshape(n, -1)
    nb_ctx = np.asarray(lib.neighbour_mean(regions, ctxs[1]), dtype=float).reshape(n, -1)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)

    feats = np.hstack([mean_bands, dspec, band_ctx, mean_pc, std_pc,
                       ctxs[0], ctxs[1], ctxs[2], ctxs[3],
                       mean_tex, nb1, nb2, nb_ctx, size])
    feats = np.nan_to_num(feats.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return feats[rows]
