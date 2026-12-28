import numpy as np
from skimage.morphology import disk, erosion, dilation, reconstruction

DESCRIPTION = "Morphological-profile MRG: seed-referenced growth on PCs filtered by edge-preserving opening-closing by reconstruction (seeds and orientation from the filtered PC1), with each region described by its mean extended morphological profile (openings/closings by reconstruction at several radii on the leading PCs), mean spectrum, PC spread, neighbour context and size, classified by an RBF SVM."

PARAMS = {
    "grow_pcs": 10,
    "grow_radius": 1,
    "T_I": 0.35,
    "T_O": 20.0,
    "grid": 3,
    "nbins": 256,
    "emp_pcs": 4,
    "emp_radii": [1, 3, 5, 8],
    "feat_pcs": 10,
    "eps": 1e-12,
}

CLASSIFIER = {"kernel": "rbf", "C": 10.0, "gamma": "scale"}

LABELING = "region"


def _open_rec(img, r):
    se = disk(int(r))
    ero = erosion(img, se)
    ero = np.minimum(ero, img)
    return reconstruction(ero, img, method="dilation")


def _close_rec(img, r):
    se = disk(int(r))
    dil = dilation(img, se)
    dil = np.maximum(dil, img)
    return reconstruction(dil, img, method="erosion")


def _oc_filter(img, r):
    # alternating opening-closing by reconstruction: edge-preserving simplification
    return _close_rec(_open_rec(img, r), r)


def segment(ctx, params):
    k = int(params["grow_pcs"])
    r = int(params["grow_radius"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    space = np.empty_like(pcs)
    for c in range(k):
        space[:, :, c] = _oc_filter(np.ascontiguousarray(pcs[:, :, c]), r)
    space = np.ascontiguousarray(space)
    pc1 = space[:, :, 0]
    lo, hi = pc1.min(), pc1.max()
    seed_value = (pc1 - lo) / (hi - lo + params["eps"])
    orient = ctx.lib.orientation(seed_value)
    return ctx.grow(space, units=None, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed_value, orient=orient, use_orientation=True)


def _emp(ctx, params):
    m = int(params["emp_pcs"])
    pcs = ctx.pcs[:, :, :m].astype(np.float64)
    layers = []
    for c in range(m):
        ch = np.ascontiguousarray(pcs[:, :, c])
        layers.append(ch)
        for r in params["emp_radii"]:
            layers.append(_open_rec(ch, r))
            layers.append(_close_rec(ch, r))
    return np.stack(layers, axis=2)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    k = int(params["feat_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)
    emp = _emp(ctx, params)
    m_emp = lib.region_mean(regions, emp)
    m_pcs = lib.region_mean(regions, pcs)
    s_pcs = lib.region_std(regions, pcs)
    n_pcs = lib.neighbour_mean(regions, m_pcs)
    m_bands = lib.region_mean(regions, ctx.bands)
    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)
    F = np.hstack([
        np.asarray(m_emp, dtype=np.float64)[rows],
        np.asarray(m_bands, dtype=np.float64)[rows],
        np.asarray(s_pcs, dtype=np.float64)[rows],
        np.asarray(n_pcs, dtype=np.float64)[rows],
        size[rows],
    ])
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
