import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import reconstruction

DESCRIPTION = "Morphological-profile superpixel MRG: the MRG rule is applied to fine SLIC superpixels built on smoothed principal components (seeds and orientation from a morphologically levelled PC1), and each grown region is described by its mean extended morphological profile (openings and closings by reconstruction of the leading PCs at several scales), its mean PCs and spread, grouped band means and spectral-derivative means, one- and two-hop neighbour context and its size, classified by an RBF SVM."

PARAMS = {
    "sp_smooth_sigma": 0.7,
    "sp_size": 6.0,
    "sp_compactness": 0.1,
    "sp_n_pcs": 5,
    "T_I": 0.30,
    "T_O": 25.0,
    "grid": 3,
    "nbins": 256,
    "n_pcs": 10,
    "mp_n_pcs": 4,
    "mp_radii": [1, 2, 4, 7, 11],
    "seed_level_radius": 1,
    "band_groups": 24,
    "deriv_groups": 12,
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


def _open_rec(img, r):
    size = 2 * int(r) + 1
    seed = ndi.grey_erosion(img, size=(size, size))
    seed = np.minimum(seed, img)
    return reconstruction(seed, img, method="dilation")


def _close_rec(img, r):
    size = 2 * int(r) + 1
    seed = ndi.grey_dilation(img, size=(size, size))
    seed = np.maximum(seed, img)
    return reconstruction(seed, img, method="erosion")


def _norm01(x, eps):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo + eps)


def segment(ctx, params):
    eps = params["eps"]
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    space = _smooth(pcs, params["sp_smooth_sigma"])

    ksp = max(1, min(int(params["sp_n_pcs"]), k))
    sp_img = space[:, :, :ksp]
    n_seg = max(16, int(ctx.H * ctx.W / float(params["sp_size"])))
    units = ctx.lib.superpixels(sp_img, n_segments=n_seg,
                                compactness=float(params["sp_compactness"]), sigma=0.0)

    pc1 = _norm01(space[:, :, 0], eps)
    r = int(params["seed_level_radius"])
    if r > 0:
        lev = 0.5 * (_open_rec(_close_rec(pc1, r), r) + _close_rec(_open_rec(pc1, r), r))
    else:
        lev = pc1
    seed_value = _norm01(lev, eps)
    orient = ctx.lib.orientation(seed_value)

    return ctx.grow(space, units=units, T_I=params["T_I"], T_O=params["T_O"],
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed_value, orient=orient, use_orientation=True)


def _morph_profile(pcs, m, radii):
    chans = []
    for j in range(m):
        x = pcs[:, :, j].astype(np.float64)
        chans.append(x)
        for r in radii:
            chans.append(_open_rec(x, r))
            chans.append(_close_rec(x, r))
    return np.stack(chans, axis=2)


def _group_mean(arr, g):
    B = arr.shape[2]
    g = max(1, min(int(g), B))
    idx = np.array_split(np.arange(B), g)
    return np.stack([arr[:, :, ii].mean(axis=2) for ii in idx], axis=2)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    k = int(params["n_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)

    m = max(1, min(int(params["mp_n_pcs"]), k))
    mp = _morph_profile(pcs, m, params["mp_radii"])
    m_mp = np.asarray(lib.region_mean(regions, mp), dtype=np.float64)

    m_pcs = np.asarray(lib.region_mean(regions, pcs), dtype=np.float64)
    s_pcs = np.asarray(lib.region_std(regions, pcs), dtype=np.float64)

    bands = ctx.bands.astype(np.float64)
    grp = _group_mean(bands, params["band_groups"])
    m_grp = np.asarray(lib.region_mean(regions, grp), dtype=np.float64)

    if bands.shape[2] > 1:
        deriv = np.diff(bands, axis=2)
        dgrp = _group_mean(deriv, params["deriv_groups"])
        m_der = np.asarray(lib.region_mean(regions, dgrp), dtype=np.float64)
    else:
        m_der = np.zeros((m_pcs.shape[0], 1))

    local = np.hstack([m_pcs, m_mp])
    nb1 = np.nan_to_num(np.asarray(lib.neighbour_mean(regions, local), dtype=np.float64))
    nb2 = np.nan_to_num(np.asarray(lib.neighbour_mean(regions, nb1[:, :k]), dtype=np.float64))

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)

    F = np.hstack([
        m_pcs[rows],
        s_pcs[rows],
        m_mp[rows],
        m_grp[rows],
        m_der[rows],
        nb1[rows],
        nb2[rows],
        size[rows],
    ])
    fill = params["nan_fill"]
    return np.nan_to_num(F, nan=fill, posinf=fill, neginf=fill).astype(np.float64)
