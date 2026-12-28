import numpy as np

DESCRIPTION = "Edge-aware multiscale MRG on compact watershed basins of the spectral gradient (the shared high-purity growth of both parents), described by the extended morphological profile and wide spatial-context hierarchy (two-scale smoothed full-band spectra, four-scale PC context, one- and two-hop neighbour spectra, neighbour EMP) plus neighbour-averaged mid-scale PC context, and classified with an RBF SVM whose C and gamma sit between Parent 1 (better on Pavia) and Parent 2 (better OA_grp on Pavia) to balance fit and smoothness for unseen Indian Pines regions."

PARAMS = {
    "grad_pcs": 10,          # PCs used for the spectral gradient
    "grad_sigma": 0.7,       # pre-smoothing before the gradient
    "unit_size": 9,          # target watershed basin size in pixels
    "ws_compactness": 0.01,  # compactness of the watershed basins
    "space_pcs": 10,         # PCs used in the growth space
    "space_sigma": 1.5,      # smoothing for the context half of the growth space
    "context_weight": 0.7,   # weight of the smoothed half in the growth space
    "T_I": 0.33,             # RMS distance to seed
    "T_O": 45.0,             # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "homog_sigma": 2.0,      # smoothing of gradient for the homogeneity seed image
    "orient_sigma": 1.0,     # smoothing of the structure image before orientation
    "feat_pcs": 10,
    "ctx_sigma1": 2.0,       # multiscale PC context scales for features
    "ctx_sigma2": 5.0,
    "ctx_sigma3": 10.0,
    "ctx_sigma4": 16.0,
    "band_ctx_sigma": 2.5,   # smoothing of full-band spectra for band context
    "band_ctx_sigma2": 6.0,  # wider full-band context
    "emp_pcs": 4,            # PCs used for the extended morphological profile
    "emp_r1": 2,             # structuring-element radii of the profile
    "emp_r2": 4,
    "emp_r3": 7,
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 40.0, "gamma": "0.85*scale"}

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


def _emp(pcs, n_pcs, radii, eps):
    """Extended morphological profile: opening and closing by reconstruction."""
    from skimage.morphology import reconstruction, erosion, dilation, disk
    layers = []
    for c in range(min(n_pcs, pcs.shape[2])):
        img = _norm01(pcs[:, :, c].astype(np.float64), eps)
        layers.append(img)
        for r in radii:
            se = disk(int(r))
            seed_o = erosion(img, se)
            op = reconstruction(seed_o, img, method="dilation")
            seed_c = dilation(img, se)
            cl = reconstruction(seed_c, img, method="erosion")
            layers.append(op)
            layers.append(cl)
    return np.ascontiguousarray(np.stack(layers, axis=2), dtype=np.float64)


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
    eps = float(params["eps"])
    k = int(params["feat_pcs"])
    pcs = np.ascontiguousarray(ctx.pcs[:, :, :k], dtype=np.float64)
    bands = np.asarray(ctx.bands, dtype=np.float64)

    mean_pc = np.asarray(lib.region_mean(regions, pcs), dtype=float)
    std_pc = np.asarray(lib.region_std(regions, pcs), dtype=float)
    mean_bands = np.asarray(lib.region_mean(regions, bands), dtype=float)

    # spatial context of the full spectrum at two scales
    band_ctx = np.asarray(lib.region_mean(
        regions, _smooth_stack(bands, float(params["band_ctx_sigma"]))), dtype=float)
    band_ctx2 = np.asarray(lib.region_mean(
        regions, _smooth_stack(bands, float(params["band_ctx_sigma2"]))), dtype=float)

    # four-scale PC context
    ctxs = []
    for key in ("ctx_sigma1", "ctx_sigma2", "ctx_sigma3", "ctx_sigma4"):
        ctxs.append(np.asarray(lib.region_mean(
            regions, _smooth_stack(pcs, float(params[key]))), dtype=float))

    # extended morphological profile (structure at several scales)
    radii = [int(params["emp_r1"]), int(params["emp_r2"]), int(params["emp_r3"])]
    emp = _emp(pcs, int(params["emp_pcs"]), radii, eps)
    emp_mean = np.asarray(lib.region_mean(regions, emp), dtype=float)

    # one- and two-hop neighbour spectra, neighbour EMP, neighbour mid-scale context
    nb1 = np.asarray(lib.neighbour_mean(regions, mean_pc), dtype=float)
    nb2 = np.asarray(lib.neighbour_mean(regions, nb1), dtype=float)
    nb_emp = np.asarray(lib.neighbour_mean(regions, emp_mean), dtype=float)
    nb_ctx = np.asarray(lib.neighbour_mean(regions, ctxs[1]), dtype=float)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)

    feats = np.hstack([
        mean_bands[rows],
        band_ctx[rows],
        band_ctx2[rows],
        mean_pc[rows],
        std_pc[rows],
        ctxs[0][rows],
        ctxs[1][rows],
        ctxs[2][rows],
        ctxs[3][rows],
        emp_mean[rows],
        nb_emp[rows],
        nb1[rows],
        nb2[rows],
        nb_ctx[rows],
        size[rows],
    ])
    return np.nan_to_num(feats.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
