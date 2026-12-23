import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from sklearn.cluster import MiniBatchKMeans

DESCRIPTION = "Compact-watershed MRG with a multi-scale label-free context pyramid: compact watershed basins on a multi-PC gradient, seeded on a regular lattice, are grown seed-referenced in 10-PC space (V histogram seeds, loose orientation test, 2x2 grid), and each region is described by its spectrum and PC statistics plus a widened context (first- and second-ring neighbour PCs, Gaussian-smoothed PCs at three scales and k-means spectral-word compositions at three scales) so that regions never seen in training are recognised from their surroundings, classified by an RBF SVM."

PARAMS = {
    "ws_pcs": 5,            # PCs used for the gradient
    "ws_step": 4,           # lattice spacing of watershed markers (pixels)
    "ws_compactness": 0.02, # compactness of the watershed on a [0,1] gradient
    "grad_sigma": 0.5,      # pre-smoothing before the Sobel gradient
    "grad_pct": 99.0,       # percentile used to normalise the gradient
    "grow_pcs": 10,         # PCs forming the growth space
    "T_I": 0.35,            # RMS distance threshold to the seed
    "T_O": 60.0,            # orientation tolerance (degrees)
    "grid": 2,
    "nbins": 64,
    "km_k": 24,             # number of spectral words
    "km_pcs": 10,           # PCs used for the words
    "km_sample": 20000,     # pixels sampled to fit the words
    "km_batch": 2048,
    "km_iter": 100,
    "bow_sigma_1": 3.0,     # scales of the word-composition context
    "bow_sigma_2": 8.0,
    "bow_sigma_3": 16.0,
    "bow_weight": 2.0,      # multiplier on word-composition features
    "ctx_sigma_1": 3.0,     # Gaussian scales of smoothed-PC context
    "ctx_sigma_2": 7.0,
    "ctx_sigma_3": 14.0,
    "ctx_weight": 1.0,
    "nb_weight": 1.0,       # first-ring neighbour PCs
    "nb2_weight": 1.0,      # second-ring neighbour PCs
    "band_weight": 1.0,
}

CLASSIFIER = {"kernel": "rbf", "C": 100.0, "gamma": "scale"}

LABELING = "region"


def _clean(a):
    return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _units(ctx, params):
    H, W = ctx.H, ctx.W
    pcs = np.asarray(ctx.pcs, dtype=np.float64)
    k = int(params["ws_pcs"])
    gs = float(params["grad_sigma"])
    grad = np.zeros((H, W), dtype=np.float64)
    for c in range(k):
        ch = pcs[:, :, c]
        if gs > 0:
            ch = ndi.gaussian_filter(ch, gs)
        gy = ndi.sobel(ch, axis=0)
        gx = ndi.sobel(ch, axis=1)
        grad += gx * gx + gy * gy
    grad = np.sqrt(grad / max(k, 1))
    hi = np.percentile(grad, float(params["grad_pct"]))
    if hi < 1e-12:
        hi = 1.0
    grad = np.clip(grad / hi, 0.0, 1.0)

    step = max(2, int(params["ws_step"]))
    markers = np.zeros((H, W), dtype=np.int64)
    rs = np.arange(step // 2, H, step)
    cs = np.arange(step // 2, W, step)
    lab = 1
    for r in rs:
        for c in cs:
            markers[r, c] = lab
            lab += 1
    ws = watershed(grad, markers=markers, compactness=float(params["ws_compactness"]))
    _, inv = np.unique(ws.ravel(), return_inverse=True)
    return inv.reshape(H, W).astype(np.int64)


def segment(ctx, params):
    units = _units(ctx, params)
    space = np.ascontiguousarray(np.asarray(ctx.pcs, dtype=np.float64)[..., :int(params["grow_pcs"])])
    return ctx.grow(space, units=units, T_I=float(params["T_I"]), T_O=float(params["T_O"]),
                    grid=int(params["grid"]), nbins=int(params["nbins"]),
                    seed_value=ctx.V, orient=ctx.orientation, use_orientation=True)


def _words(ctx, params):
    H, W = ctx.H, ctx.W
    kp = int(params["km_pcs"])
    X = np.asarray(ctx.pcs, dtype=np.float64)[..., :kp].reshape(-1, kp)
    n = X.shape[0]
    m = min(n, int(params["km_sample"]))
    idx = ctx.rng.choice(n, size=m, replace=False)
    seed = int(ctx.rng.integers(0, 2 ** 31 - 1))
    km = MiniBatchKMeans(n_clusters=int(params["km_k"]), batch_size=int(params["km_batch"]),
                         max_iter=int(params["km_iter"]), n_init=3, random_state=seed)
    km.fit(X[idx])
    return km.predict(X).reshape(H, W)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    rows = np.asarray(rows)
    pcs = np.asarray(ctx.pcs, dtype=np.float64)

    band_mean = _clean(lib.region_mean(regions, ctx.bands))
    pc_mean = _clean(lib.region_mean(regions, pcs))
    pc_std = _clean(lib.region_std(regions, pcs))
    nb1 = _clean(lib.neighbour_mean(regions, pc_mean))
    nb2 = _clean(lib.neighbour_mean(regions, nb1))

    cw = float(params["ctx_weight"])
    ctx_feats = []
    for key in ("ctx_sigma_1", "ctx_sigma_2", "ctx_sigma_3"):
        s = float(params[key])
        sm = np.empty_like(pcs)
        for c in range(pcs.shape[2]):
            sm[:, :, c] = ndi.gaussian_filter(pcs[:, :, c], s)
        ctx_feats.append(cw * _clean(lib.region_mean(regions, sm))[rows])

    words = _words(ctx, params)
    K = int(params["km_k"])
    onehot = [(words == j).astype(np.float64) for j in range(K)]
    bw = float(params["bow_weight"])
    bow_feats = []
    for key in ("bow_sigma_1", "bow_sigma_2", "bow_sigma_3"):
        s = float(params[key])
        hist = np.empty((ctx.H, ctx.W, K), dtype=np.float64)
        for j in range(K):
            hist[:, :, j] = ndi.gaussian_filter(onehot[j], s)
        bow_feats.append(bw * _clean(lib.region_mean(regions, hist))[rows])

    size = np.log1p(np.asarray(lib.region_size(regions), dtype=np.float64)).reshape(-1, 1)
    feats = np.hstack([
        float(params["band_weight"]) * band_mean[rows],
        pc_mean[rows],
        pc_std[rows],
        float(params["nb_weight"]) * nb1[rows],
        float(params["nb2_weight"]) * nb2[rows],
        size[rows],
    ] + ctx_feats + bow_feats)
    return _clean(feats)
