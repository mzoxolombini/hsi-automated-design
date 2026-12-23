import numpy as np

DESCRIPTION = "Morphological-profile MRG: SLIC superpixels are grown seed-referenced in a joint space of PC spectra and an extended morphological profile (openings/closings by reconstruction at several radii on the leading PCs), seeded from a profile-flatness image and oriented by the reconstruction-filtered first PC, and regions are described by their spectra, multiscale morphological profile and its neighbourhood context for an RBF SVM."

PARAMS = {
    "sp_pcs": 5,             # PCs used to build SLIC superpixels
    "sp_size": 12,           # target superpixel size in pixels
    "sp_compactness": 0.1,
    "sp_sigma": 0.5,
    "emp_pcs": 4,            # PCs used for the morphological profile
    "emp_r1": 1,             # structuring-element radii
    "emp_r2": 3,
    "emp_r3": 6,
    "space_pcs": 10,         # PCs in the growth space
    "emp_weight": 0.6,       # weight of profile channels in the growth space
    "T_I": 0.38,             # RMS distance to seed
    "T_O": 45.0,             # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "flat_sigma": 1.5,       # smoothing of the profile-flatness seed image
    "orient_sigma": 1.0,     # smoothing before orientation
    "feat_pcs": 10,
    "ctx_sigma": 4.0,        # spatial context of profile features
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 50.0, "gamma": "scale"}


def _norm01(img, eps):
    lo = float(np.min(img))
    hi = float(np.max(img))
    return (img - lo) / max(hi - lo, eps)


def _disk(r):
    r = int(max(r, 0))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (yy * yy + xx * xx) <= r * r


def _open_rec(img, fp):
    from scipy.ndimage import grey_erosion
    from skimage.morphology import reconstruction
    seed = grey_erosion(img, footprint=fp)
    seed = np.minimum(seed, img)
    return reconstruction(seed, img, method="dilation")


def _close_rec(img, fp):
    from scipy.ndimage import grey_dilation
    from skimage.morphology import reconstruction
    seed = grey_dilation(img, footprint=fp)
    seed = np.maximum(seed, img)
    return reconstruction(seed, img, method="erosion")


def _emp(X, radii):
    chans = []
    for c in range(X.shape[2]):
        ch = np.ascontiguousarray(X[:, :, c], dtype=np.float64)
        for r in radii:
            fp = _disk(r)
            chans.append(_open_rec(ch, fp))
            chans.append(_close_rec(ch, fp))
    return np.stack(chans, axis=2)


def _smooth_stack(X, sigma):
    from scipy.ndimage import gaussian_filter
    out = np.empty(X.shape, dtype=np.float64)
    for c in range(X.shape[2]):
        out[:, :, c] = gaussian_filter(X[:, :, c].astype(np.float64), sigma=sigma)
    return out


def _radii(params):
    return [int(params["emp_r1"]), int(params["emp_r2"]), int(params["emp_r3"])]


def segment(ctx, params):
    from scipy.ndimage import gaussian_filter
    lib = ctx.lib
    eps = float(params["eps"])

    # SLIC units on normalised leading PCs
    sp = np.asarray(ctx.pcs[:, :, :int(params["sp_pcs"])], dtype=np.float64)
    spn = np.empty(sp.shape, dtype=np.float64)
    for c in range(sp.shape[2]):
        spn[:, :, c] = _norm01(sp[:, :, c], eps)
    units = lib.superpixels(spn, size=int(params["sp_size"]),
                            compactness=float(params["sp_compactness"]),
                            sigma=float(params["sp_sigma"]))
    units = np.asarray(units, dtype=np.int64)

    # extended morphological profile
    ep = int(params["emp_pcs"])
    X = np.asarray(ctx.pcs[:, :, :ep], dtype=np.float64)
    emp = _emp(X, _radii(params))

    k = int(params["space_pcs"])
    spec = np.asarray(ctx.pcs[:, :, :k], dtype=np.float64)
    space = np.ascontiguousarray(np.concatenate([spec, emp * float(params["emp_weight"])], axis=2))

    # profile flatness: small open/close spread at the largest radius means a flat interior
    nr = len(_radii(params))
    spread = np.zeros(X.shape[:2], dtype=np.float64)
    for c in range(ep):
        base = c * 2 * nr
        o = emp[:, :, base + 2 * (nr - 1)]
        cl = emp[:, :, base + 2 * (nr - 1) + 1]
        spread += np.abs(cl - o)
    flat = 1.0 - _norm01(gaussian_filter(spread, sigma=float(params["flat_sigma"])), eps)

    # orientation of the reconstruction-filtered first PC (mid-radius opening/closing average)
    mid = 2 * 1
    pc1f = 0.5 * (emp[:, :, mid] + emp[:, :, mid + 1])
    struct = gaussian_filter(_norm01(pc1f, eps), sigma=float(params["orient_sigma"]))
    orient = lib.orientation(struct)

    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=flat, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    k = int(params["feat_pcs"])
    pcs = np.ascontiguousarray(ctx.pcs[:, :, :k], dtype=np.float64)

    mean_pc = np.asarray(lib.region_mean(regions, pcs), dtype=float)
    n = mean_pc.shape[0]
    std_pc = np.asarray(lib.region_std(regions, pcs), dtype=float).reshape(n, -1)
    mean_bands = np.asarray(lib.region_mean(regions, ctx.bands), dtype=float).reshape(n, -1)

    ep = int(params["emp_pcs"])
    emp = _emp(np.asarray(ctx.pcs[:, :, :ep], dtype=np.float64), _radii(params))
    mean_emp = np.asarray(lib.region_mean(regions, emp), dtype=float).reshape(n, -1)
    ctx_emp = np.asarray(lib.region_mean(regions, _smooth_stack(emp, float(params["ctx_sigma"]))),
                         dtype=float).reshape(n, -1)

    base = np.hstack([mean_pc, mean_emp])
    nb1 = np.asarray(lib.neighbour_mean(regions, base), dtype=float).reshape(n, -1)
    nb2 = np.asarray(lib.neighbour_mean(regions, nb1), dtype=float).reshape(n, -1)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)

    feats = np.hstack([mean_bands, mean_pc, std_pc, mean_emp, ctx_emp, nb1, nb2, size])
    feats = np.nan_to_num(feats.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return feats[rows]
