import numpy as np
from scipy import ndimage as ndi

DESCRIPTION = "Spectral-shape MRG with a self-calibrating threshold: pixels grow on illumination-invariant unit-normalised grouped-band spectra (plus a damped PC brightness term), with T_I set per scene from the distribution of neighbouring-pixel distances, seeds and orientation from the smoothed mean-brightness image, and each region described by its mean spectrum, spectral-derivative profile, multi-window local mean and local texture (std) of the PCs, neighbour context and size, classified by an RBF SVM."

PARAMS = {
    "band_groups": 24,
    "grow_sigma": 1.0,
    "shape_weight": 1.0,
    "brightness_pcs": 3,
    "brightness_weight": 0.5,
    "ti_quantile": 0.5,
    "ti_factor": 1.6,
    "ti_min": 0.05,
    "ti_max": 1.0,
    "ti_sample": 200000,
    "T_O": 20.0,
    "grid": 3,
    "nbins": 256,
    "feat_pcs": 10,
    "win_sizes": [3, 7, 15, 31],
    "deriv_groups": 24,
    "eps": 1e-12,
    "nan_fill": 0.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 20.0, "gamma": "scale"}

LABELING = "region"


def _smooth(img, s):
    img = img.astype(np.float64)
    if s <= 0:
        return img
    if img.ndim == 2:
        return ndi.gaussian_filter(img, sigma=s)
    return ndi.gaussian_filter(img, sigma=(s, s, 0))


def _grouped(bands, g):
    B = bands.shape[2]
    g = max(1, min(int(g), B))
    groups = np.array_split(np.arange(B), g)
    return np.stack([bands[..., idx].mean(axis=2) for idx in groups], axis=2).astype(np.float64)


def _growth_space(ctx, params):
    eps = float(params["eps"])
    grp = _smooth(_grouped(ctx.bands, params["band_groups"]), float(params["grow_sigma"]))
    g = grp.shape[2]
    # shape: remove per-pixel offset, then unit-normalise (scaled so RMS distance ~ chord distance)
    centred = grp - grp.mean(axis=2, keepdims=True)
    norm = np.sqrt((centred ** 2).sum(axis=2, keepdims=True)) + eps
    shape = centred / norm * np.sqrt(g) * float(params["shape_weight"])
    k = int(params["brightness_pcs"])
    bright = _smooth(ctx.pcs[:, :, :k], float(params["grow_sigma"])) * float(params["brightness_weight"])
    # balance the brightness block's contribution to the RMS over all channels
    bright = bright * np.sqrt(g / max(k, 1))
    space = np.ascontiguousarray(np.concatenate([shape, bright], axis=2))
    level = grp.mean(axis=2)
    return space, level


def _adaptive_ti(space, params, rng):
    d = space.shape[2]
    dh = np.sqrt(((space[:, 1:, :] - space[:, :-1, :]) ** 2).sum(axis=2) / d).ravel()
    dv = np.sqrt(((space[1:, :, :] - space[:-1, :, :]) ** 2).sum(axis=2) / d).ravel()
    dist = np.concatenate([dh, dv])
    n = int(params["ti_sample"])
    if dist.size > n:
        dist = dist[rng.choice(dist.size, size=n, replace=False)]
    q = float(np.quantile(dist, float(params["ti_quantile"])))
    t = q * float(params["ti_factor"])
    return float(np.clip(t, float(params["ti_min"]), float(params["ti_max"])))


def segment(ctx, params):
    space, level = _growth_space(ctx, params)
    rng = np.random.default_rng(12345)
    T_I = _adaptive_ti(space, params, rng)
    lo, hi = level.min(), level.max()
    seed_value = (level - lo) / (hi - lo + float(params["eps"]))
    orient = ctx.lib.orientation(seed_value)
    return ctx.grow(space, units=None, T_I=T_I, T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=seed_value, orient=orient, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    k = int(params["feat_pcs"])
    pcs = ctx.pcs[:, :, :k].astype(np.float64)

    # multi-window local mean and local standard deviation (texture) of the PCs
    layers = [pcs]
    for w in params["win_sizes"]:
        w = int(w)
        m = ndi.uniform_filter(pcs, size=(w, w, 1))
        m2 = ndi.uniform_filter(pcs * pcs, size=(w, w, 1))
        sd = np.sqrt(np.maximum(m2 - m * m, 0.0))
        layers.append(m)
        layers.append(sd)
    loc = np.concatenate(layers, axis=2)
    m_loc = np.asarray(lib.region_mean(regions, loc), dtype=np.float64)

    m_bands = np.asarray(lib.region_mean(regions, ctx.bands), dtype=np.float64)

    grp = _grouped(ctx.bands, params["deriv_groups"])
    deriv = np.diff(grp, axis=2)
    m_deriv = np.asarray(lib.region_mean(regions, deriv), dtype=np.float64)

    m_pcs = np.asarray(lib.region_mean(regions, pcs), dtype=np.float64)
    s_pcs = np.asarray(lib.region_std(regions, pcs), dtype=np.float64)
    n_pcs = np.asarray(lib.neighbour_mean(regions, m_pcs), dtype=np.float64)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)

    F = np.hstack([
        m_loc[rows],
        m_bands[rows],
        m_deriv[rows],
        s_pcs[rows],
        n_pcs[rows],
        size[rows],
    ])
    fill = float(params["nan_fill"])
    return np.nan_to_num(F, nan=fill, posinf=fill, neginf=fill).astype(np.float64)
