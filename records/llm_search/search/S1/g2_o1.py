import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

DESCRIPTION = "Morphological-watershed MRG: compact watershed superpixels cut along a multi-PC spectral gradient are grown seed-referenced in PC space, and each region is described by its spectrum, PC statistics, extended morphological profile (openings/closings of leading PCs) and two rings of neighbourhood context for an RBF SVM."

PARAMS = {
    "ws_pcs": 4,              # PCs used for the spectral gradient
    "ws_step": 3,             # marker spacing in pixels (superpixel ~ step^2)
    "ws_compactness": 0.01,   # compact-watershed compactness on [0,1] gradient
    "grad_sigma": 0.5,        # Gaussian smoothing before Sobel
    "grad_pct": 99.0,         # percentile used to normalise the gradient
    "grow_pcs": 10,           # PCs forming the growth space
    "T_I": 0.35,              # RMS distance threshold to the seed
    "T_O": 60.0,              # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "emp_pcs": 3,             # PCs used for the morphological profile
    "emp_size1": 3,           # structuring element sizes
    "emp_size2": 7,
    "ring2_weight": 0.5,      # weight of second-ring context
}

CLASSIFIER = {"kernel": "rbf", "C": 100.0, "gamma": "scale"}

LABELING = "region"


def _spectral_gradient(pcs, k, sigma, pct):
    H, W = pcs.shape[:2]
    g2 = np.zeros((H, W), dtype=np.float64)
    for c in range(k):
        ch = np.asarray(pcs[:, :, c], dtype=np.float64)
        if sigma > 0:
            ch = ndi.gaussian_filter(ch, sigma)
        gx = ndi.sobel(ch, axis=1)
        gy = ndi.sobel(ch, axis=0)
        g2 += gx * gx + gy * gy
    g = np.sqrt(g2)
    s = np.percentile(g, pct)
    if s < 1e-12:
        s = 1.0
    return np.clip(g / s, 0.0, 1.0)


def _watershed_units(pcs, params):
    H, W = pcs.shape[:2]
    grad = _spectral_gradient(pcs, int(params["ws_pcs"]), float(params["grad_sigma"]),
                              float(params["grad_pct"]))
    step = max(1, int(params["ws_step"]))
    markers = np.zeros((H, W), dtype=np.int64)
    off = step // 2
    rr = np.arange(off, H, step)
    cc = np.arange(off, W, step)
    R, C = np.meshgrid(rr, cc, indexing="ij")
    markers[R.ravel(), C.ravel()] = np.arange(1, R.size + 1)
    lab = watershed(grad, markers=markers, compactness=float(params["ws_compactness"]))
    _, inv = np.unique(lab.ravel(), return_inverse=True)
    return inv.reshape(H, W).astype(np.int64)


def segment(ctx, params):
    pcs = np.ascontiguousarray(ctx.pcs, dtype=np.float64)
    units = _watershed_units(pcs, params)
    k_g = int(params["grow_pcs"])
    space = np.ascontiguousarray(pcs[:, :, :k_g])
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def _emp(pcs, params):
    k = int(params["emp_pcs"])
    sizes = [int(params["emp_size1"]), int(params["emp_size2"])]
    layers = []
    for c in range(k):
        ch = np.asarray(pcs[:, :, c], dtype=np.float64)
        for s in sizes:
            layers.append(ndi.grey_opening(ch, size=(s, s)))
            layers.append(ndi.grey_closing(ch, size=(s, s)))
    return np.stack(layers, axis=2)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    pcs = np.asarray(ctx.pcs, dtype=np.float64)
    band_mean = np.nan_to_num(np.asarray(lib.region_mean(regions, ctx.bands), dtype=np.float64))
    pc_mean = np.nan_to_num(np.asarray(lib.region_mean(regions, pcs), dtype=np.float64))
    pc_std = np.nan_to_num(np.asarray(lib.region_std(regions, pcs), dtype=np.float64))
    emp_mean = np.nan_to_num(np.asarray(lib.region_mean(regions, _emp(pcs, params)), dtype=np.float64))
    nb1 = np.nan_to_num(np.asarray(lib.neighbour_mean(regions, pc_mean), dtype=np.float64))
    nb2 = np.nan_to_num(np.asarray(lib.neighbour_mean(regions, nb1), dtype=np.float64))
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)
    feats = np.hstack([
        band_mean[rows],
        pc_mean[rows],
        pc_std[rows],
        emp_mean[rows],
        nb1[rows],
        float(params["ring2_weight"]) * nb2[rows],
        size[rows],
    ])
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
