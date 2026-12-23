import numpy as np
from scipy import ndimage as ndi

DESCRIPTION = "Combined spatially anchored context MRG: Parent 2's seed-referenced growth on lightly smoothed ten-PC vectors (T_I=0.35) and its compact 32-group band spectrum with smoothed context (strong on Indian Pines, Pavia and Salinas), fused with Parent 1's wide-scale PC pyramid and two-hop neighbourhood context (which gave perfect held-out-region accuracy on Botswana), plus replicated centroid coordinates and region size, classified by an RBF SVM."

PARAMS = {
    "grow_sigma": 1.0,
    "T_I": 0.35,
    "T_O": 20.0,
    "grid": 3,
    "nbins": 256,
    "n_pcs": 10,
    "context_sigmas": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
    "nb_sigma_index": 2,
    "band_groups": 32,
    "band_context_sigmas": [2.0, 6.0],
    "coord_repeats": 6,
    "eps": 1e-12,
    "nan_fill": 0.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 30.0, "gamma": "scale"}

LABELING = "region"


def _smooth(img, s):
    if s <= 0:
        return img.astype(np.float64)
    if img.ndim == 2:
        return ndi.gaussian_filter(img.astype(np.float64), sigma=s)
    return ndi.gaussian_filter(img.astype(np.float64), sigma=(s, s, 0))


def _neighbour_mean_csr(indptr, nbrs, feats):
    indptr = np.asarray(indptr, dtype=np.int64)
    nbrs = np.asarray(nbrs, dtype=np.int64)
    n = feats.shape[0]
    counts = np.diff(indptr)
    out = np.zeros_like(feats, dtype=np.float64)
    if nbrs.size > 0:
        owner = np.repeat(np.arange(n), counts)
        np.add.at(out, owner, feats[nbrs])
    nz = counts > 0
    out[nz] /= counts[nz, None]
    out[~nz] = feats[~nz]
    return out


def segment(ctx, params):
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    space = _smooth(pcs, params["grow_sigma"])
    pc1 = space[:, :, 0]
    lo, hi = pc1.min(), pc1.max()
    seed_value = (pc1 - lo) / (hi - lo + params["eps"])
    orient = ctx.lib.orientation(seed_value)
    return ctx.grow(space, units=None, T_I=params["T_I"], T_O=params["T_O"],
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed_value, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    H, W = regions.shape[:2]

    # multi-scale PC pyramid (adds the wide scale that helped Botswana)
    stack = [pcs]
    for s in params["context_sigmas"]:
        stack.append(_smooth(pcs, s))
    ctx_img = np.concatenate(stack, axis=2)
    m_ctx = np.asarray(lib.region_mean(regions, ctx_img), dtype=np.float64)
    m_pcs = m_ctx[:, :k]
    s_pcs = np.nan_to_num(np.asarray(lib.region_std(regions, pcs), dtype=np.float64))

    # compact grouped band spectrum plus smoothed context
    bands = ctx.bands
    B = bands.shape[2]
    g = max(1, min(int(params["band_groups"]), B))
    groups = np.array_split(np.arange(B), g)
    grouped = np.stack([bands[..., idx].astype(np.float64).mean(axis=2) for idx in groups], axis=2)
    gstack = [grouped]
    for s in params["band_context_sigmas"]:
        gstack.append(_smooth(grouped, s))
    gimg = np.concatenate(gstack, axis=2)
    m_groups = np.asarray(lib.region_mean(regions, gimg), dtype=np.float64)

    # one-hop and two-hop context of touching regions
    j = int(params["nb_sigma_index"])
    nb_in = np.hstack([m_pcs, s_pcs, m_ctx[:, k * j:k * (j + 1)]])
    indptr, nbrs = lib.region_adjacency(regions)
    nb1 = _neighbour_mean_csr(indptr, nbrs, nb_in)
    nb2 = _neighbour_mean_csr(indptr, nbrs, nb1)

    # centroid coordinates, repeated to keep weight after standardisation
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    coords = np.stack([rr / max(H - 1, 1), cc / max(W - 1, 1)], axis=2)
    m_xy = np.asarray(lib.region_mean(regions, coords), dtype=np.float64)
    rep = max(1, int(params["coord_repeats"]))
    m_xy = np.repeat(m_xy, rep, axis=1)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)

    F = np.hstack([
        m_ctx[rows],
        m_groups[rows],
        s_pcs[rows],
        nb1[rows],
        nb2[rows],
        m_xy[rows],
        size[rows],
    ])
    fill = params["nan_fill"]
    return np.nan_to_num(F, nan=fill, posinf=fill, neginf=fill).astype(np.float64)
