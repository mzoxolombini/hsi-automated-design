import numpy as np
from scipy import ndimage as ndi
from sklearn.cluster import MiniBatchKMeans

DESCRIPTION = "Bag-of-spectral-words MRG: SLIC superpixels on lightly smoothed leading PCs are grown seed-referenced in 10-PC space, and each region is described by an unsupervised spectral codebook (k-means words over PC pixels) as its own word histogram plus word-frequency histograms of its surroundings at several Gaussian radii, together with its PC mean/std, coarse band-group spectrum and adjacency-diffused PC means, so that unseen regions are classified from the composition of the land-cover mixture around them by an RBF SVM."

PARAMS = {
    "sp_size": 12,            # target superpixel size in pixels
    "sp_compactness": 0.1,
    "sp_sigma": 0.5,
    "sp_pcs": 6,              # PCs used to build superpixels
    "pre_sigma": 0.7,         # light Gaussian pre-smoothing of PCs before SLIC
    "grow_pcs": 10,           # PCs forming the growth space
    "T_I": 0.35,              # RMS distance threshold to the seed
    "T_O": 60.0,              # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "n_words": 32,            # size of the spectral codebook
    "word_pcs": 10,           # PCs used to learn the codebook
    "km_sample": 30000,       # pixels sampled to fit the codebook
    "km_batch": 4096,
    "km_n_init": 3,
    "km_max_iter": 100,
    "soft_tau": 1.0,          # temperature of soft word assignment (relative to median distance)
    "bow_sigma_1": 3.0,       # Gaussian radii of the surrounding word histograms
    "bow_sigma_2": 8.0,
    "bow_sigma_3": 18.0,
    "band_groups": 16,        # contiguous spectral groups
    "pc_sigma": 4.0,          # smoothed-PC context scale
    "eps": 1e-9,
}

CLASSIFIER = {"kernel": "rbf", "C": 100.0, "gamma": "scale"}

LABELING = "region"


def segment(ctx, params):
    lib = ctx.lib
    pcs = np.ascontiguousarray(ctx.pcs, dtype=np.float64)
    k = int(params["sp_pcs"])
    sp_in = np.empty(pcs.shape[:2] + (k,), dtype=np.float64)
    for c in range(k):
        sp_in[..., c] = ndi.gaussian_filter(pcs[..., c], sigma=float(params["pre_sigma"]), mode="reflect")
    units = lib.superpixels(sp_in, size=int(params["sp_size"]),
                            compactness=float(params["sp_compactness"]),
                            sigma=float(params["sp_sigma"]))
    space = np.ascontiguousarray(pcs[..., :int(params["grow_pcs"])])
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def _clean(a):
    return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _group_bands(band_mean, n_groups):
    B = band_mean.shape[1]
    n_groups = max(1, min(int(n_groups), B))
    idx = np.array_split(np.arange(B), n_groups)
    return np.stack([band_mean[:, g].mean(axis=1) for g in idx], axis=1)


def _word_maps(ctx, params):
    """Soft assignment of every pixel to an unsupervised spectral codebook."""
    H, W = ctx.H, ctx.W
    kp = int(params["word_pcs"])
    X = np.asarray(ctx.pcs[..., :kp], dtype=np.float64).reshape(-1, kp)
    n = X.shape[0]
    m = min(int(params["km_sample"]), n)
    idx = ctx.rng.choice(n, size=m, replace=False)
    seed = int(ctx.rng.integers(0, 2 ** 31 - 1))
    K = int(params["n_words"])
    km = MiniBatchKMeans(n_clusters=K, batch_size=int(params["km_batch"]),
                         n_init=int(params["km_n_init"]), max_iter=int(params["km_max_iter"]),
                         random_state=seed)
    km.fit(X[idx])
    C = km.cluster_centers_
    # squared distances in chunks
    out = np.empty((n, K), dtype=np.float32)
    cn = (C ** 2).sum(axis=1)
    step = 65536
    for s in range(0, n, step):
        xb = X[s:s + step]
        d2 = (xb ** 2).sum(axis=1)[:, None] - 2.0 * xb @ C.T + cn[None, :]
        out[s:s + step] = np.maximum(d2, 0.0)
    med = float(np.median(out[idx[:min(m, 5000)]].min(axis=1))) + 1e-6
    tau = float(params["soft_tau"]) * med
    z = -(out - out.min(axis=1, keepdims=True)) / tau
    np.exp(z, out=out)
    out /= out.sum(axis=1, keepdims=True)
    return out.reshape(H, W, K)


def _smooth_stack(img, sigma):
    res = np.empty(img.shape, dtype=np.float32)
    for c in range(img.shape[2]):
        res[..., c] = ndi.gaussian_filter(img[..., c], sigma=sigma, mode="reflect")
    return res


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    pcs = np.asarray(ctx.pcs, dtype=np.float64)

    sizes = np.asarray(lib.region_size(regions), dtype=np.float64)

    # spectral content of the region itself
    band_grp = _clean(_group_bands(_clean(lib.region_mean(regions, ctx.bands)), params["band_groups"]))
    pc_mean = _clean(lib.region_mean(regions, pcs))
    pc_std = _clean(lib.region_std(regions, pcs))

    # adjacency context
    nb1 = _clean(lib.neighbour_mean(regions, pc_mean))
    nb2 = _clean(lib.neighbour_mean(regions, nb1))
    sm_pc = np.empty(pcs.shape, dtype=np.float64)
    for c in range(pcs.shape[2]):
        sm_pc[..., c] = ndi.gaussian_filter(pcs[..., c], sigma=float(params["pc_sigma"]), mode="reflect")
    sm_pc = _clean(lib.region_mean(regions, sm_pc))

    # bag of spectral words: own composition and surrounding compositions
    words = _word_maps(ctx, params)
    bow_own = _clean(lib.region_mean(regions, words))
    bows = [np.sqrt(np.maximum(bow_own, 0.0))]
    for key in ("bow_sigma_1", "bow_sigma_2", "bow_sigma_3"):
        sm = _smooth_stack(words, float(params[key]))
        bows.append(np.sqrt(np.maximum(_clean(lib.region_mean(regions, sm)), 0.0)))
        del sm
    del words

    log_size = np.log1p(sizes).reshape(-1, 1)

    feats = np.hstack([
        band_grp[rows],
        pc_mean[rows],
        pc_std[rows],
        nb1[rows],
        nb2[rows],
        sm_pc[rows],
    ] + [b[rows] for b in bows] + [log_size[rows]])
    return _clean(feats)
