import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import reconstruction

DESCRIPTION = "Homogeneity-seeded structure-tensor MRG with morphological profiles: seeds are drawn from a local-homogeneity image so growth starts in uniform interiors, orientation comes from a doubled-angle structure tensor of the leading PCs, growth runs on a joint space of smoothed PCs and z-scored illumination-invariant spectral shape, and each small region is described by an extended morphological profile (openings/closings by reconstruction of the leading PCs), spectral shape and its derivative, light Gaussian context, touching-region context, centroid and size, classified by an RBF SVM."

PARAMS = {
    "grow_sigma": 1.0,
    "n_pcs": 10,
    "shape_groups": 16,
    "shape_weight": 0.7,
    "T_I": 0.32,
    "T_O": 30.0,
    "grid": 3,
    "nbins": 256,
    "homog_pcs": 3,
    "homog_size": 5,
    "tensor_pcs": 3,
    "tensor_sigma": 1.5,
    "emp_pcs": 4,
    "emp_sizes": [3, 7, 13],
    "context_sigmas": [3.0, 10.0],
    "feat_groups": 24,
    "coord_repeats": 4,
    "eps": 1e-12,
    "nan_fill": 0.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 30.0, "gamma": "scale"}

LABELING = "region"


def _smooth(img, s):
    img = img.astype(np.float64)
    if s <= 0:
        return img
    if img.ndim == 2:
        return ndi.gaussian_filter(img, sigma=s)
    return ndi.gaussian_filter(img, sigma=(s, s, 0))


def _zscore(img, eps):
    flat = img.reshape(-1, img.shape[2])
    mu = flat.mean(axis=0)
    sd = flat.std(axis=0)
    return (img - mu) / (sd + eps)


def _band_groups(bands, g):
    B = bands.shape[2]
    g = max(1, min(int(g), B))
    idx = np.array_split(np.arange(B), g)
    out = np.empty(bands.shape[:2] + (len(idx),), dtype=np.float64)
    for j, ii in enumerate(idx):
        out[:, :, j] = bands[:, :, ii].astype(np.float64).mean(axis=2)
    return out


def _shape(grp, eps):
    c = grp - grp.mean(axis=2, keepdims=True)
    n = np.sqrt((c ** 2).sum(axis=2, keepdims=True))
    return c / (n + eps) * np.sqrt(grp.shape[2])


def _unit(img, eps):
    lo, hi = img.min(), img.max()
    return (img - lo) / (hi - lo + eps)


def segment(ctx, params):
    eps = params["eps"]
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    sp = _smooth(pcs, params["grow_sigma"])

    grp = _band_groups(ctx.bands, params["shape_groups"])
    shp = _smooth(_shape(grp, eps), params["grow_sigma"])
    shp = _zscore(shp, eps) * float(params["shape_weight"])
    space = np.concatenate([sp, shp], axis=2)

    # local homogeneity as seed value: uniform interiors are seeded first
    m = max(1, min(int(params["homog_pcs"]), k))
    sz = int(params["homog_size"])
    var = np.zeros(pcs.shape[:2], dtype=np.float64)
    for j in range(m):
        x = sp[:, :, j]
        mu = ndi.uniform_filter(x, size=sz)
        mu2 = ndi.uniform_filter(x * x, size=sz)
        var += np.maximum(mu2 - mu * mu, 0.0)
    homog = 1.0 / (1.0 + np.sqrt(var / m))
    seed_value = _unit(homog, eps)

    # doubled-angle structure-tensor orientation of the leading PCs
    t = max(1, min(int(params["tensor_pcs"]), k))
    Jxx = np.zeros_like(var)
    Jyy = np.zeros_like(var)
    Jxy = np.zeros_like(var)
    for j in range(t):
        x = sp[:, :, j]
        gx = ndi.sobel(x, axis=1)
        gy = ndi.sobel(x, axis=0)
        Jxx += gx * gx
        Jyy += gy * gy
        Jxy += gx * gy
    ts = float(params["tensor_sigma"])
    Jxx = ndi.gaussian_filter(Jxx, ts)
    Jyy = ndi.gaussian_filter(Jyy, ts)
    Jxy = ndi.gaussian_filter(Jxy, ts)
    orient = np.degrees(np.arctan2(2.0 * Jxy, Jxx - Jyy))

    return ctx.grow(space, units=None, T_I=params["T_I"], T_O=params["T_O"],
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed_value, orient=orient, use_orientation=True)


def _emp(pcs, sizes):
    out = []
    for j in range(pcs.shape[2]):
        x = pcs[:, :, j].astype(np.float64)
        out.append(x)
        for s in sizes:
            s = int(s)
            er = ndi.grey_erosion(x, size=(s, s))
            opn = reconstruction(er, x, method="dilation")
            di = ndi.grey_dilation(x, size=(s, s))
            cls = reconstruction(di, x, method="erosion")
            out.append(opn)
            out.append(cls)
    return np.stack(out, axis=2)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    eps = params["eps"]
    rows = np.asarray(rows)
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    H, W = regions.shape[:2]

    m_pcs = np.asarray(lib.region_mean(regions, pcs), dtype=np.float64)
    s_pcs = np.nan_to_num(np.asarray(lib.region_std(regions, pcs), dtype=np.float64))

    # extended morphological profile of the leading PCs
    e = max(1, min(int(params["emp_pcs"]), k))
    emp = _emp(pcs[:, :, :e], params["emp_sizes"])
    m_emp = np.asarray(lib.region_mean(regions, emp), dtype=np.float64)

    # light Gaussian context
    cstack = [_smooth(pcs, s) for s in params["context_sigmas"]]
    if cstack:
        m_ctx = np.asarray(lib.region_mean(regions, np.concatenate(cstack, axis=2)), dtype=np.float64)
    else:
        m_ctx = np.zeros((m_pcs.shape[0], 0))

    # spectral level, shape and derivative
    grp = _band_groups(ctx.bands, params["feat_groups"])
    m_grp = np.nan_to_num(np.asarray(lib.region_mean(regions, grp), dtype=np.float64))
    c = m_grp - m_grp.mean(axis=1, keepdims=True)
    shape = c / (np.linalg.norm(c, axis=1, keepdims=True) + eps) * np.sqrt(c.shape[1])
    dshape = np.diff(shape, axis=1) if shape.shape[1] > 1 else np.zeros((shape.shape[0], 0))

    # touching-region context
    local = np.nan_to_num(np.hstack([m_pcs, s_pcs]))
    nb = np.asarray(lib.neighbour_mean(regions, local), dtype=np.float64)
    bad = ~np.isfinite(nb)
    if bad.any():
        nb = nb.copy()
        nb[bad] = local[bad]

    # centroid
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    coords = np.stack([rr / max(H - 1, 1), cc / max(W - 1, 1)], axis=2)
    m_xy = np.asarray(lib.region_mean(regions, coords), dtype=np.float64)
    m_xy = np.repeat(m_xy, max(1, int(params["coord_repeats"])), axis=1)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)

    F = np.hstack([
        m_pcs[rows],
        s_pcs[rows],
        m_emp[rows],
        m_ctx[rows],
        m_grp[rows],
        shape[rows],
        dshape[rows],
        nb[rows],
        m_xy[rows],
        size[rows],
    ])
    fill = params["nan_fill"]
    return np.nan_to_num(F, nan=fill, posinf=fill, neginf=fill).astype(np.float64)
