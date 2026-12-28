import numpy as np

DESCRIPTION = "Superpixel MRG: seed-referenced region growing over small SLIC superpixels in leading-PC space (orientation test and grid kept), so regions become spectrally coherent multi-pixel units instead of single noisy pixels, described by mean/std of PCs, grouped band means, neighbour-context PC means and size, classified with an RBF SVM."

PARAMS = {
    "sp_size": 12,          # target superpixel size in pixels
    "sp_compactness": 0.1,
    "sp_sigma": 0.5,
    "sp_pcs": 5,            # PCs used to build superpixels
    "grow_pcs": 5,          # PCs used as growth space
    "T_I": 0.35,            # RMS distance threshold in standardised PC space
    "T_O": 45.0,            # orientation threshold in degrees
    "grid": 4,
    "nbins": 64,
    "band_groups": 16,      # contiguous band groups for mean-spectrum features
    "feat_pcs": 10,
    "nan_fill": 0.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 50.0, "gamma": "scale"}

LABELING = "region"


def segment(ctx, params):
    lib = ctx.lib
    sp_img = ctx.pcs[..., :int(params["sp_pcs"])]
    units = lib.superpixels(sp_img, size=int(params["sp_size"]),
                            compactness=params["sp_compactness"], sigma=params["sp_sigma"])
    space = ctx.pcs[..., :int(params["grow_pcs"])]
    return ctx.grow(space, units=units, T_I=params["T_I"], T_O=params["T_O"],
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    k = int(params["feat_pcs"])
    pcs = ctx.pcs[..., :k]

    m_pcs = lib.region_mean(regions, pcs)
    s_pcs = lib.region_std(regions, pcs)
    n_pcs = lib.neighbour_mean(regions, m_pcs)

    B = ctx.bands.shape[2]
    g = max(1, min(int(params["band_groups"]), B))
    groups = np.array_split(np.arange(B), g)
    grouped = np.stack([ctx.bands[..., idx].mean(axis=2) for idx in groups], axis=2)
    m_bands = lib.region_mean(regions, grouped)

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=float)).reshape(-1, 1)

    F = np.hstack([
        np.asarray(m_pcs, dtype=float)[rows],
        np.asarray(s_pcs, dtype=float)[rows],
        np.asarray(n_pcs, dtype=float)[rows],
        np.asarray(m_bands, dtype=float)[rows],
        size[rows],
    ])
    fill = params["nan_fill"]
    return np.nan_to_num(F, nan=fill, posinf=fill, neginf=fill)
