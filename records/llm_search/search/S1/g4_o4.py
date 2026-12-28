import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import felzenszwalb

DESCRIPTION = "Edge-aware graph MRG with spatial priors: Felzenszwalb graph segments on the leading PCs, cut by a fine block lattice to bound their size, are grown seed-referenced in Gaussian-smoothed PC space with seeds ranked on a smoothed PC1 histogram and orientation from that smoothed PC1, and each region is described by its spectrum, PC statistics, neighbour context and replicated normalised centroid coordinates so that unseen regions are classified by both spectrum and spatial location with an RBF SVM."

PARAMS = {
    "fz_pcs": 3,            # PCs used for the Felzenszwalb graph
    "fz_scale": 30.0,       # Felzenszwalb scale (larger -> bigger segments)
    "fz_sigma": 0.5,        # Felzenszwalb pre-smoothing
    "fz_min_size": 6,       # minimum segment size in pixels
    "block": 6,             # block lattice size bounding unit extent (pixels)
    "space_sigma": 0.7,     # Gaussian smoothing of the growth space
    "grow_pcs": 10,         # PCs forming the growth space
    "seed_sigma": 1.0,      # smoothing of PC1 used for seeds and orientation
    "T_I": 0.35,            # RMS distance threshold to the seed
    "T_O": 60.0,            # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "ctx_sigma": 4.0,       # Gaussian scale of local-window PC context
    "coord_reps": 12,       # replications of centroid coordinates (feature weight)
}

CLASSIFIER = {"kernel": "rbf", "C": 200.0, "gamma": "scale"}

LABELING = "region"


def _to_unit(img):
    img = np.asarray(img, dtype=np.float64)
    lo = np.percentile(img, 1.0)
    hi = np.percentile(img, 99.0)
    if hi - lo < 1e-12:
        hi = lo + 1.0
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0)


def _units(ctx, params):
    H, W = ctx.H, ctx.W
    k = int(params["fz_pcs"])
    img = np.stack([_to_unit(ctx.pcs[:, :, c]) for c in range(k)], axis=2)
    if k == 1:
        img = img[:, :, 0]
        fz = felzenszwalb(img, scale=float(params["fz_scale"]), sigma=float(params["fz_sigma"]),
                          min_size=int(params["fz_min_size"]), channel_axis=None)
    else:
        fz = felzenszwalb(img, scale=float(params["fz_scale"]), sigma=float(params["fz_sigma"]),
                          min_size=int(params["fz_min_size"]), channel_axis=-1)
    b = max(2, int(params["block"]))
    rr = (np.arange(H) // b)[:, None]
    cc = (np.arange(W) // b)[None, :]
    nbc = (W + b - 1) // b
    blk = rr * nbc + cc
    combo = fz.astype(np.int64) * (int(blk.max()) + 1) + blk.astype(np.int64)
    # split combos into connected pieces so each unit is spatially contiguous
    _, inv = np.unique(combo.ravel(), return_inverse=True)
    inv = inv.reshape(H, W)
    out = np.full((H, W), -1, dtype=np.int64)
    nxt = 0
    objs = ndi.find_objects(inv + 1)
    for lab, sl in enumerate(objs):
        if sl is None:
            continue
        mask = inv[sl] == lab
        cl, n = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
        sub = out[sl]
        sub[mask] = cl[mask] - 1 + nxt
        out[sl] = sub
        nxt += n
    return out


def segment(ctx, params):
    units = _units(ctx, params)
    k_g = int(params["grow_pcs"])
    s = float(params["space_sigma"])
    space = np.empty((ctx.H, ctx.W, k_g), dtype=np.float64)
    for c in range(k_g):
        ch = np.asarray(ctx.pcs[:, :, c], dtype=np.float64)
        space[:, :, c] = ndi.gaussian_filter(ch, s) if s > 0 else ch
    pc1 = ndi.gaussian_filter(np.asarray(ctx.pcs[:, :, 0], dtype=np.float64), float(params["seed_sigma"]))
    seed_value = _to_unit(pc1)
    orient = ctx.lib.orientation(seed_value)
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed_value, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    H, W = regions.shape
    pcs = np.asarray(ctx.pcs, dtype=np.float64)
    band_mean = np.nan_to_num(np.asarray(lib.region_mean(regions, ctx.bands), dtype=np.float64))
    pc_mean = np.nan_to_num(np.asarray(lib.region_mean(regions, pcs), dtype=np.float64))
    pc_std = np.nan_to_num(np.asarray(lib.region_std(regions, pcs), dtype=np.float64))
    nb1 = np.nan_to_num(np.asarray(lib.neighbour_mean(regions, pc_mean), dtype=np.float64))
    cs = float(params["ctx_sigma"])
    sm = np.empty_like(pcs)
    for c in range(pcs.shape[2]):
        sm[:, :, c] = ndi.gaussian_filter(pcs[:, :, c], cs)
    sm_mean = np.nan_to_num(np.asarray(lib.region_mean(regions, sm), dtype=np.float64))
    yy, xx = np.mgrid[0:H, 0:W]
    coords = np.stack([yy / max(H - 1, 1), xx / max(W - 1, 1)], axis=2).astype(np.float64)
    cmean = np.nan_to_num(np.asarray(lib.region_mean(regions, coords), dtype=np.float64))
    reps = max(1, int(params["coord_reps"]))
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)
    feats = np.hstack([
        band_mean[rows],
        pc_mean[rows],
        pc_std[rows],
        nb1[rows],
        sm_mean[rows],
        np.tile(cmean[rows], (1, reps)),
        size[rows],
    ])
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
