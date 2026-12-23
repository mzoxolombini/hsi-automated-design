import numpy as np
from scipy import ndimage as ndi

DESCRIPTION = "SLIC-superpixel MRG grown seed-referenced in 10-PC space, whose region descriptor targets spectrally confusable classes (Indian Pines) by adding the band-group spectral shape (first differences), one- and two-hop size-weighted neighbour diffusion of the band-group spectrum, a fourth EMP scale and a very-wide Gaussian context scale, so that unseen regions are classified from both fine spectral detail and field-scale spatial context by an RBF SVM."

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
    "band_groups": 32,      # contiguous spectral groups replacing the raw band mean
    "ctx_sigma_1": 2.0,     # Gaussian scales of smoothed-PC context
    "ctx_sigma_2": 5.0,
    "ctx_sigma_3": 10.0,
    "ctx_sigma_4": 20.0,    # field-scale context
    "ctx_pcs": 10,          # PCs used in context blocks
    "emp_pcs": 4,           # PCs used for the morphological profile
    "emp_size1": 3,         # structuring element sizes
    "emp_size2": 7,
    "emp_size3": 13,
    "emp_size4": 21,
    "hops_far": 4,          # number of diffusion hops for the far context
    "band_hops": 2,         # diffusion hops applied to the band-group spectrum
    "deriv_weight": 1.0,    # scale of spectral-shape (difference) block
    "eps": 1e-9,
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


def _clean(a):
    return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _smooth_pcs(pcs, sigma):
    out = np.empty(pcs.shape, dtype=np.float64)
    for c in range(pcs.shape[2]):
        out[..., c] = ndi.gaussian_filter(pcs[..., c], sigma=sigma, mode="reflect")
    return out


def _emp(pcs, params):
    k = min(int(params["emp_pcs"]), pcs.shape[2])
    sizes = [int(params["emp_size1"]), int(params["emp_size2"]),
             int(params["emp_size3"]), int(params["emp_size4"])]
    layers = []
    for c in range(k):
        ch = pcs[:, :, c]
        for s in sizes:
            layers.append(ndi.grey_opening(ch, size=(s, s)))
            layers.append(ndi.grey_closing(ch, size=(s, s)))
    return np.stack(layers, axis=2)


def _group_bands(band_mean, n_groups):
    B = band_mean.shape[1]
    n_groups = max(1, min(int(n_groups), B))
    idx = np.array_split(np.arange(B), n_groups)
    return np.stack([band_mean[:, g].mean(axis=1) for g in idx], axis=1)


def _diffuse(indptr, neigh, feats, sizes, eps):
    # one hop of size-weighted averaging over each region and its touching regions
    n = feats.shape[0]
    indptr = np.asarray(indptr, dtype=np.int64)
    neigh = np.asarray(neigh, dtype=np.int64)
    counts = np.diff(indptr)
    src = np.repeat(np.arange(n, dtype=np.int64), counts)
    w = sizes[neigh]
    acc = feats * sizes[:, None]
    np.add.at(acc, src, feats[neigh] * w[:, None])
    wsum = sizes.copy()
    np.add.at(wsum, src, w)
    return acc / (wsum[:, None] + eps)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    eps = float(params["eps"])
    pcs_all = np.asarray(ctx.pcs, dtype=np.float64)
    pcs = pcs_all[..., :int(params["ctx_pcs"])]

    sizes = np.asarray(lib.region_size(regions), dtype=np.float64)
    indptr, neigh = lib.region_adjacency(regions)

    band_mean = _clean(lib.region_mean(regions, ctx.bands))
    band_grp = _clean(_group_bands(band_mean, params["band_groups"]))

    # spectral shape: first differences of the band-group spectrum
    if band_grp.shape[1] > 1:
        band_der = float(params["deriv_weight"]) * np.diff(band_grp, axis=1)
    else:
        band_der = np.zeros((band_grp.shape[0], 1))

    # neighbourhood-diffused band-group spectrum
    bdiff = band_grp
    band_ctx = []
    for _ in range(max(1, int(params["band_hops"]))):
        bdiff = _clean(_diffuse(indptr, neigh, bdiff, sizes, eps))
        band_ctx.append(bdiff)

    pc_mean = _clean(lib.region_mean(regions, pcs_all))
    pc_std = _clean(lib.region_std(regions, pcs))
    emp_mean = _clean(lib.region_mean(regions, _emp(pcs_all, params)))

    ctx_mean = pc_mean[:, :pcs.shape[2]]
    d1 = _clean(_diffuse(indptr, neigh, ctx_mean, sizes, eps))
    d2 = _clean(_diffuse(indptr, neigh, d1, sizes, eps))
    dfar = d2
    for _ in range(max(0, int(params["hops_far"]) - 2)):
        dfar = _clean(_diffuse(indptr, neigh, dfar, sizes, eps))

    # neighbourhood spread: how heterogeneous the surroundings are
    sq = _clean(_diffuse(indptr, neigh, ctx_mean ** 2, sizes, eps))
    nb_spread = np.sqrt(np.maximum(sq - d1 ** 2, 0.0))

    sm1 = _clean(lib.region_mean(regions, _smooth_pcs(pcs, float(params["ctx_sigma_1"]))))
    sm2 = _clean(lib.region_mean(regions, _smooth_pcs(pcs, float(params["ctx_sigma_2"]))))
    sm3 = _clean(lib.region_mean(regions, _smooth_pcs(pcs, float(params["ctx_sigma_3"]))))
    sm4 = _clean(lib.region_mean(regions, _smooth_pcs(pcs, float(params["ctx_sigma_4"]))))

    log_size = np.log1p(sizes).reshape(-1, 1)

    blocks = [
        band_grp[rows],
        band_der[rows],
    ]
    blocks += [b[rows] for b in band_ctx]
    blocks += [
        pc_mean[rows],
        pc_std[rows],
        emp_mean[rows],
        d1[rows],
        d2[rows],
        dfar[rows],
        nb_spread[rows],
        sm1[rows],
        sm2[rows],
        sm3[rows],
        sm4[rows],
        log_size[rows],
    ]
    return _clean(np.hstack(blocks))
