DESCRIPTION = "Baseline MRG: pixel-by-pixel seed-referenced region growing on the V channel with histogram-frequency seeds, an orientation test and a 3x3 grid; regions described by 88 GLCM features and the mean spectrum; RBF SVM tuned for spectral features with a slightly looser intensity threshold."

PARAMS = {"T_I": 0.05, "T_O": 12.0, "grid": 3, "nbins": 256, "features": "GLCM+M"}

CLASSIFIER = {"kernel": "rbf", "C": 20.0, "gamma": "scale"}

LABELING = "region"


def segment(ctx, params):
    return ctx.grow(ctx.V, units=None, T_I=params["T_I"], T_O=params["T_O"], grid=params["grid"],
                    nbins=params["nbins"], seed_value=ctx.V, orient=ctx.orientation)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    parts = []
    fs = params["features"]
    if "GLCM" in fs:
        parts.append(lib.glcm88(regions, ctx.V, rows=rows))
    if "M" in fs.split("+"):
        parts.append(lib.region_mean(regions, ctx.bands)[rows])
    if "S" in fs.split("+"):
        parts.append(lib.region_std(regions, ctx.pcs)[rows])
    return __import__("numpy").hstack(parts)
