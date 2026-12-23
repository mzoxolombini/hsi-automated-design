import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import felzenszwalb

DESCRIPTION = "Graph-based (Felzenszwalb) boundary-adherent units capped by a fine lattice are grown seed-referenced in 10-PC space, and each region is described by its grouped spectrum, PC statistics, local-variance texture and exact surround-ring statistics (mean PCs of the pixels within several Chebyshev radii of the region but outside it, with ring-versus-region contrast), so that unseen regions are classified from what immediately surrounds them rather than from smoothed or adjacency-diffused context, by an RBF SVM."

PARAMS = {
    "fz_pcs": 3,            # PCs used by the graph-based segmentation
    "fz_scale": 1.0,
    "fz_sigma": 0.5,
    "fz_min_size": 4,
    "lattice": 4,           # block size capping unit extent (pixels)
    "grow_pcs": 10,
    "T_I": 0.35,
    "T_O": 60.0,
    "grid": 2,
    "nbins": 64,
    "band_groups": 32,
    "ring_r1": 2,           # Chebyshev radii of surround rings
    "ring_r2": 5,
    "ring_r3": 9,
    "ring_pcs": 10,
    "tex_pcs": 3,           # PCs for local-variance texture
    "tex_win": 5,
    "contrast_weight": 1.0,
    "eps": 1e-9,
}

CLASSIFIER = {"kernel": "rbf", "C": 100.0, "gamma": "scale"}

LABELING = "region"


def _clean(a):
    return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _units(ctx, params):
    H, W = ctx.H, ctx.W
    pcs = np.asarray(ctx.pcs, dtype=np.float64)
    k = int(params["fz_pcs"])
    img = pcs[..., :k].copy()
    for c in range(k):
        ch = img[..., c]
        lo, hi = np.percentile(ch, 1.0), np.percentile(ch, 99.0)
        if hi - lo < 1e-12:
            hi = lo + 1.0
        img[..., c] = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
    try:
        fz = felzenszwalb(img, scale=float(params["fz_scale"]), sigma=float(params["fz_sigma"]),
                          min_size=int(params["fz_min_size"]), channel_axis=-1)
    except TypeError:
        fz = felzenszwalb(img, scale=float(params["fz_scale"]), sigma=float(params["fz_sigma"]),
                          min_size=int(params["fz_min_size"]), multichannel=True)
    fz = np.asarray(fz, dtype=np.int64)
    s = max(2, int(params["lattice"]))
    rr = (np.arange(H) // s)[:, None]
    cc = (np.arange(W) // s)[None, :]
    nbc = (W + s - 1) // s
    block = (rr * nbc + cc).astype(np.int64)
    key = fz * (block.max() + 1) + block
    _, inv = np.unique(key.ravel(), return_inverse=True)
    return inv.reshape(H, W).astype(np.int64)


def segment(ctx, params):
    units = _units(ctx, params)
    space = np.ascontiguousarray(np.asarray(ctx.pcs, dtype=np.float64)[..., :int(params["grow_pcs"])])
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def _group_bands(band_mean, n_groups):
    B = band_mean.shape[1]
    n_groups = max(1, min(int(n_groups), B))
    idx = np.array_split(np.arange(B), n_groups)
    return np.stack([band_mean[:, g].mean(axis=1) for g in idx], axis=1)


def _ring_means(regions, X, radii, region_mean, eps):
    # exact mean of the pixels lying within Chebyshev radius r of a region but outside it,
    # weighted by how many region pixels each surround pixel touches
    H, W = regions.shape
    n = int(regions.max()) + 1
    R = int(max(radii))
    rp = np.pad(regions, R, mode="constant", constant_values=-1)
    same = {r: np.zeros((H, W), dtype=np.float64) for r in radii}
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            m = max(abs(dy), abs(dx))
            sh = rp[R + dy:R + dy + H, R + dx:R + dx + W]
            eq = (sh == regions)
            for r in radii:
                if m <= r:
                    same[r] += eq
    lab = regions.ravel()
    d = X.shape[2]
    out = []
    for r in radii:
        size = 2 * r + 1
        area = float(size * size)
        N = ndi.uniform_filter(np.ones((H, W), dtype=np.float64), size=size, mode="constant") * area
        c = same[r]
        wsum = np.bincount(lab, weights=(N - c).ravel(), minlength=n)
        ring = np.empty((n, d), dtype=np.float64)
        for j in range(d):
            xj = X[..., j]
            S = ndi.uniform_filter(xj, size=size, mode="constant") * area
            tot = np.bincount(lab, weights=S.ravel(), minlength=n)
            own = np.bincount(lab, weights=(xj * c).ravel(), minlength=n)
            ring[:, j] = (tot - own) / np.maximum(wsum, eps)
        empty = wsum < 0.5
        if np.any(empty):
            ring[empty] = region_mean[empty]
        out.append(_clean(ring))
    return out


def _local_std(X, k, win):
    k = min(int(k), X.shape[2])
    layers = []
    for c in range(k):
        ch = X[..., c]
        m = ndi.uniform_filter(ch, size=win, mode="reflect")
        m2 = ndi.uniform_filter(ch * ch, size=win, mode="reflect")
        layers.append(np.sqrt(np.maximum(m2 - m * m, 0.0)))
    return np.stack(layers, axis=2)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    regions = np.asarray(regions, dtype=np.int64)
    eps = float(params["eps"])
    pcs_all = np.asarray(ctx.pcs, dtype=np.float64)
    rp = pcs_all[..., :int(params["ring_pcs"])]

    band_mean = _clean(lib.region_mean(regions, ctx.bands))
    band_grp = _clean(_group_bands(band_mean, params["band_groups"]))
    pc_mean = _clean(lib.region_mean(regions, pcs_all))
    pc_std = _clean(lib.region_std(regions, pcs_all))
    tex = _clean(lib.region_mean(regions, _local_std(pcs_all, params["tex_pcs"], int(params["tex_win"]))))

    radii = [int(params["ring_r1"]), int(params["ring_r2"]), int(params["ring_r3"])]
    own = pc_mean[:, :rp.shape[2]]
    rings = _ring_means(regions, rp, radii, own, eps)
    cw = float(params["contrast_weight"])
    contrast = cw * (own - rings[0])

    sizes = np.asarray(lib.region_size(regions), dtype=np.float64)
    log_size = np.log1p(sizes).reshape(-1, 1)

    feats = np.hstack([
        band_grp[rows],
        pc_mean[rows],
        pc_std[rows],
        tex[rows],
        rings[0][rows],
        rings[1][rows],
        rings[2][rows],
        contrast[rows],
        log_size[rows],
    ])
    return _clean(feats)
