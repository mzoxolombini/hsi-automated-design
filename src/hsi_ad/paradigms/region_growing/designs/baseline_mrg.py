"""Baseline MRG, the seed design of every LLM search (generation 0)."""
import numpy as np

DESCRIPTION = ("Baseline MRG: pixel-by-pixel seed-referenced region growing on the V channel with "
               "histogram-frequency seeds, an orientation test and a 3x3 grid; regions described by 88 GLCM "
               "features and the mean spectrum; linear SVM.")

PARAMS = {"T_I": 0.04, "T_O": 10.0, "grid": 3, "nbins": 256, "features": "GLCM+M"}

CLASSIFIER = {"kernel": "linear", "C": 1.0}


def segment(ctx, params):
    return ctx.grow(ctx.V, units=None, T_I=params["T_I"], T_O=params["T_O"], grid=params["grid"],
                    nbins=params["nbins"], seed_value=ctx.V, orient=ctx.orientation)


def region_features(ctx, regions, rows, params):
    lib = ctx.lib
    names = params["features"].split("+")
    parts = []
    if "GLCM" in names:
        parts.append(lib.glcm88(regions, ctx.V, rows=rows))
    if "M" in names:
        parts.append(lib.region_mean(regions, ctx.bands)[rows])
    if "S" in names:
        parts.append(lib.region_std(regions, ctx.pcs)[rows])
    return np.hstack(parts)
