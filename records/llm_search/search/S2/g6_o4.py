import numpy as np
from scipy import ndimage as ndi

DESCRIPTION = "Superpixel-graph MRG: tiny SLIC superpixels built on the leading PCs become the growth units of the seed-referenced MRG rule, and each resulting region is described not by a Gaussian pixel pyramid but by multi-hop graph diffusion of region descriptors over the region adjacency graph, together with an illumination-invariant spectral shape (L2-normalised band-group spectrum and its first derivative), PC spread, centroid and size, classified by an RBF SVM."

PARAMS = {
    "sp_pcs": 4,
    "sp_size": 5,
    "sp_compactness": 0.1,
    "sp_sigma": 0.0,
    "grow_sigma": 0.7,
    "T_I": 0.30,
    "T_O": 25.0,
    "grid": 3,
    "nbins": 256,
    "n_pcs": 10,
    "hops": 5,
    "hop_decay": 0.9,
    "band_groups": 24,
    "shape_weight": 1.0,
    "coord_repeats": 6,
    "eps": 1e-12,
    "nan_fill": 0.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 50.0, "gamma": "0.7*scale"}

LABELING = "region"


def _smooth(img, s):
    img = img.astype(np.float64)
    if s <= 0:
        return img
    if img.ndim == 2:
        return ndi.gaussian_filter(img, sigma=s)
    return ndi.gaussian_filter(img, sigma=(s, s, 0))


def _unit_scale(img, eps):
    img = img.astype(np.float64)
    if img.ndim == 2:
        lo, hi = img.min(), img.max()
        return (img - lo) / (hi - lo + eps)
    lo = img.reshape(-1, img.shape[2]).min(axis=0)
    hi = img.reshape(-1, img.shape[2]).max(axis=0)
    return (img - lo) / (hi - lo + eps)


def segment(ctx, params):
    eps = params["eps"]
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    space = _smooth(pcs, params["grow_sigma"])

    # tiny superpixels as growth units
    m = max(1, min(int(params["sp_pcs"]), k))
    sp_img = _unit_scale(space[:, :, :m], eps)
    units = ctx.lib.superpixels(sp_img, size=int(params["sp_size"]),
                                compactness=float(params["sp_compactness"]),
                                sigma=float(params["sp_sigma"]))
    units = np.asarray(units)
    # make sure labels are contiguous 0..n-1
    _, units = np.unique(units.ravel(), return_inverse=True)
    units = units.reshape(space.shape[:2]).astype(np.int64)

    seed_value = _unit_scale(space[:, :, 0], eps)
    orient = ctx.lib.orientation(seed_value)
    return ctx.grow(space, units=units, T_I=params["T_I"], T_O=params["T_O"],
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed_value, orient=orient, use_orientation=True)


def _band_groups(bands, g):
    B = bands.shape[2]
    g = max(1, min(int(g), B))
    idx = np.array_split(np.arange(B), g)
    out = np.empty(bands.shape[:2] + (len(idx),), dtype=np.float64)
    for j, ii in enumerate(idx):
        out[:, :, j] = bands[:, :, ii].astype(np.float64).mean(axis=2)
    return out


def _fill_from(a, b):
    a = np.asarray(a, dtype=np.float64)
    bad = ~np.isfinite(a)
    if bad.any():
        a = a.copy()
        a[bad] = b[bad]
    return a


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    eps = params["eps"]
    rows = np.asarray(rows)
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    H, W = regions.shape[:2]

    m_pcs = np.asarray(lib.region_mean(regions, pcs), dtype=np.float64)
    s_pcs = np.nan_to_num(np.asarray(lib.region_std(regions, pcs), dtype=np.float64))

    # spectral shape: normalised band-group spectrum and its derivative
    grp = _band_groups(ctx.bands, params["band_groups"])
    m_grp = np.asarray(lib.region_mean(regions, grp), dtype=np.float64)
    m_grp = np.nan_to_num(m_grp)
    centred = m_grp - m_grp.mean(axis=1, keepdims=True)
    shape = centred / (np.linalg.norm(centred, axis=1, keepdims=True) + eps)
    shape = shape * np.sqrt(shape.shape[1]) * float(params["shape_weight"])
    dshape = np.diff(shape, axis=1) if shape.shape[1] > 1 else np.zeros((shape.shape[0], 0))
    level = m_grp.mean(axis=1, keepdims=True)

    # multi-hop graph diffusion of local descriptors over the region adjacency graph
    local = np.hstack([m_pcs, s_pcs, m_grp])
    local = np.nan_to_num(local)
    hops = []
    cur = local
    decay = float(params["hop_decay"])
    w = 1.0
    for _ in range(max(1, int(params["hops"]))):
        nxt = np.asarray(lib.neighbour_mean(regions, cur), dtype=np.float64)
        nxt = _fill_from(nxt, cur)
        w *= decay
        hops.append(nxt * w)
        cur = nxt
    hop_feats = np.hstack(hops)

    # centroid coordinates
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    coords = np.stack([rr / max(H - 1, 1), cc / max(W - 1, 1)], axis=2)
    m_xy = np.asarray(lib.region_mean(regions, coords), dtype=np.float64)
    m_xy = np.repeat(m_xy, max(1, int(params["coord_repeats"])), axis=1)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)

    F = np.hstack([
        m_pcs[rows],
        s_pcs[rows],
        m_grp[rows],
        shape[rows],
        dshape[rows],
        level[rows],
        hop_feats[rows],
        m_xy[rows],
        size[rows],
    ])
    fill = params["nan_fill"]
    return np.nan_to_num(F, nan=fill, posinf=fill, neginf=fill).astype(np.float64)
