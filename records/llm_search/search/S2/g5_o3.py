import numpy as np
from scipy import ndimage as ndi

DESCRIPTION = "Spatially anchored context MRG: the same seed-referenced growth on lightly smoothed ten-PC vectors, but each region is now described by a multi-scale PC pyramid, a multi-scale band-group spectrum, its one-hop and two-hop neighbourhood means and a replicated (so it survives standardisation) normalised centroid position, so that unseen small regions in mixed-pixel scenes like Indian Pines are classified from where they lie and what surrounds them rather than from their noisy own spectrum."

PARAMS = {
    "grow_sigma": 1.0,
    "T_I": 0.32,
    "T_O": 20.0,
    "grid": 3,
    "nbins": 256,
    "n_pcs": 10,
    "context_sigmas": [1.0, 2.0, 4.0, 8.0, 16.0, 24.0, 32.0],
    "n_band_groups": 24,
    "spec_sigmas": [3.0, 10.0],
    "coord_repeats": 6,
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 50.0, "gamma": "scale"}

LABELING = "region"


def _smooth(img, s):
    if s <= 0:
        return img.astype(np.float64)
    if img.ndim == 2:
        return ndi.gaussian_filter(img.astype(np.float64), sigma=s)
    return ndi.gaussian_filter(img.astype(np.float64), sigma=(s, s, 0))


def _band_groups(bands, g):
    B = bands.shape[2]
    g = max(1, min(int(g), B))
    idx = np.array_split(np.arange(B), g)
    out = np.empty(bands.shape[:2] + (len(idx),), dtype=np.float64)
    for j, ii in enumerate(idx):
        out[:, :, j] = bands[:, :, ii].mean(axis=2)
    return out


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
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    H, W = regions.shape

    # multi-scale PC pyramid
    stack = [pcs]
    for s in params["context_sigmas"]:
        stack.append(_smooth(pcs, s))
    ctx_img = np.concatenate(stack, axis=2)
    ctx_mean = lib.region_mean(regions, ctx_img)
    pc_mean = ctx_mean[:, :k]
    pc_std = np.nan_to_num(lib.region_std(regions, pcs))

    # multi-scale band-group spectrum
    grp = _band_groups(ctx.bands.astype(np.float64), params["n_band_groups"])
    spec_stack = [grp]
    for s in params["spec_sigmas"]:
        spec_stack.append(_smooth(grp, s))
    spec = lib.region_mean(regions, np.concatenate(spec_stack, axis=2))

    # one-hop and two-hop neighbourhood means
    local = np.hstack([pc_mean, pc_std]).astype(np.float64)
    indptr, nbrs = lib.region_adjacency(regions)
    nb1 = _neighbour_mean_csr(indptr, nbrs, local)
    nb2 = _neighbour_mean_csr(indptr, nbrs, nb1)

    # normalised centroid, replicated so it keeps weight after standardisation
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    coords = np.stack([yy / max(H - 1, 1), xx / max(W - 1, 1)], axis=2)
    cen = lib.region_mean(regions, coords)
    cen = np.tile(cen, (1, int(params["coord_repeats"])))

    size = np.log1p(lib.region_size(regions).astype(np.float64))[:, None]

    parts = [
        ctx_mean[rows],
        spec[rows],
        nb1[rows],
        nb2[rows],
        pc_std[rows],
        cen[rows],
        size[rows],
    ]
    return np.nan_to_num(np.hstack(parts).astype(np.float64))
