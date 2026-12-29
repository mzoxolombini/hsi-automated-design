import numpy as np
from scipy import ndimage as ndi

DESCRIPTION = "SLIC-superpixel MRG with combined context descriptors: SLIC superpixels on leading PCs are grown seed-referenced in 10-PC space (V histogram seeds, loose orientation test, 2x2 grid), and each region is described by its mean spectrum, PC mean/std, an extended morphological profile of leading PCs, one- and two-ring neighbour PC means and region means of Gaussian-smoothed PCs at two scales, classified by an RBF SVM."

PARAMS = {
    "sp_size": 12,          # target superpixel size in pixels
    "sp_compactness": 0.1,
    "sp_sigma": 0.5,
    "sp_pcs": 5,            # PCs used to build superpixels
    "grow_pcs": 10,         # PCs forming the growth space
    "T_I": 0.35,            # RMS distance threshold to the seed
    "T_O": 60.0,            # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "ctx_sigma_1": 2.0,     # Gaussian scale of first smoothed-PC context
    "ctx_sigma_2": 5.0,     # Gaussian scale of second smoothed-PC context
    "ctx_weight": 1.0,      # multiplier for smoothed and ring-1 context
    "ring2_weight": 0.75,   # multiplier for second-ring context
    "emp_pcs": 3,           # PCs used for the morphological profile
    "emp_size1": 3,         # structuring element sizes
    "emp_size2": 7,
    "emp_weight": 1.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 100.0, "gamma": "scale"}

LABELING = "region"


def segment(ctx, params):
    lib = ctx.lib
    pcs = np.ascontiguousarray(ctx.pcs, dtype=np.float64)
    k = int(params["sp_pcs"])
    units = lib.superpixels(pcs[..., :k], size=int(params["sp_size"]),
                            compactness=float(params["sp_compactness"]),
                            sigma=float(params["sp_sigma"]))
    space = np.ascontiguousarray(pcs[..., :int(params["grow_pcs"])])
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def _smooth_pcs(pcs, sigma):
    out = np.empty(pcs.shape, dtype=np.float64)
    for c in range(pcs.shape[2]):
        out[..., c] = ndi.gaussian_filter(pcs[..., c], sigma=sigma, mode="reflect")
    return out


def _emp(pcs, params):
    k = int(params["emp_pcs"])
    sizes = [int(params["emp_size1"]), int(params["emp_size2"])]
    layers = []
    for c in range(k):
        ch = pcs[:, :, c]
        for s in sizes:
            layers.append(ndi.grey_opening(ch, size=(s, s)))
            layers.append(ndi.grey_closing(ch, size=(s, s)))
    return np.stack(layers, axis=2)


def _clean(a):
    return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    pcs = np.asarray(ctx.pcs, dtype=np.float64)
    w = float(params["ctx_weight"])
    w2 = float(params["ring2_weight"])
    we = float(params["emp_weight"])

    band_mean = _clean(lib.region_mean(regions, ctx.bands))
    pc_mean = _clean(lib.region_mean(regions, pcs))
    pc_std = _clean(lib.region_std(regions, pcs))
    emp_mean = _clean(lib.region_mean(regions, _emp(pcs, params)))
    nb1 = _clean(lib.neighbour_mean(regions, pc_mean))
    nb2 = _clean(lib.neighbour_mean(regions, nb1))
    sm1 = _clean(lib.region_mean(regions, _smooth_pcs(pcs, float(params["ctx_sigma_1"]))))
    sm2 = _clean(lib.region_mean(regions, _smooth_pcs(pcs, float(params["ctx_sigma_2"]))))
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)

    feats = np.hstack([
        band_mean[rows],
        pc_mean[rows],
        pc_std[rows],
        we * emp_mean[rows],
        w * nb1[rows],
        w2 * nb2[rows],
        w * sm1[rows],
        w * sm2[rows],
        size[rows],
    ])
    return _clean(feats)
