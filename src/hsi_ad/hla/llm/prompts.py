"""The four parts of a prompt: role, task, operator and population (Ch. 10)."""
from __future__ import annotations

import re
from typing import Any, Dict, List

ROLE = """You are an expert in hyperspectral image analysis and in the design of segmentation algorithms. \
You improve a region-growing segmentation and classification pipeline for hyperspectral images. \
Reply with a single complete Python file and nothing else."""

TASK = """## Task
The starting point is MRG, a modified region-growing method transferred from MRI. Designs are scored by the fitness below.

## Design contract. Reply with ONE complete Python file that defines:
- DESCRIPTION: one sentence describing the idea of the design
- PARAMS: dict holding every number the design uses
- CLASSIFIER: dict {{"kernel": "linear" or "rbf", "C": float, "gamma": float or "scale" or "<k>*scale"}}
  ("scale" is 1/d for d standardised features). The harness standardises the region features and trains an SVM.
- segment(ctx, params) -> H x W region map. RULE (enforced by the harness): segment must RETURN the region map
  produced by a call to ctx.grow(...), unchanged. You may choose what to grow on (space), the growth unit
  (pixels or superpixels you build), the seed_value image, the orientation map and all thresholds, but you must
  keep all four parts of the growth rule: use_orientation must stay True, distances are always to the seed, and
  growth stays inside the grid cells (grid >= 2). Any post-processing of the map (merging, relabelling,
  splitting) is not allowed. A design that breaks this rule scores 0.
- region_features(ctx, regions, rows, params) -> len(rows) x d float array: one feature vector for each region id
  in `rows` (regions is the relabelled map with ids 0..n-1; rows are the regions that hold labelled pixels).
The harness gives each pixel the label that the SVM predicts for its region.

## Building blocks (ctx.lib; numpy, scipy, scikit-image, scikit-learn and numba may also be imported):
- ctx.grow(space, units=None, T_I=0.04, T_O=10.0, grid=3, nbins=256, seed_value=None, orient=None, use_orientation=True)
    The MRG growth rule. Its four parts: (i) seeds are taken in order of histogram frequency of seed_value
    (nbins bins, computed per grid cell; ties in raster order); (ii) a candidate joins a region only if the RMS
    distance between its value in `space` and the value of the region's SEED is at most T_I; (iii) and only if its
    orientation is within T_O degrees of the seed's orientation; (iv) regions grow only inside the cells of a
    grid x grid partition.
    space: H x W or H x W x d array. units: None (pixels) or an H x W map of superpixel labels 0..n-1, in which
    case the rule is applied to superpixels (their mean value, their circular-mean orientation, the cell of their
    centroid). seed_value: H x W scalar image used for the histogram (default: first channel of space).
    orient: H x W orientation in degrees (default: orientation of seed_value). Returns an H x W region map.
- ctx.lib.superpixels(img, n_segments=None, size=None, compactness=0.1, sigma=0.0) -> H x W SLIC labels 0..n-1
- ctx.lib.orientation(img) -> H x W gradient direction in degrees
- ctx.lib.region_mean(regions, X), ctx.lib.region_std(regions, X) -> n_regions x d (X is H x W or H x W x d)
- ctx.lib.region_size(regions) -> n_regions
- ctx.lib.region_adjacency(regions) -> (indptr, neighbours) CSR of touching regions (8-neighbourhood)
- ctx.lib.neighbour_mean(regions, feats) -> mean of the features of each region's touching regions
- ctx.lib.glcm88(regions, img, rows=None, levels=8) -> 88 GLCM features of img inside each requested region
Data in ctx (unlabelled only; labels are never visible to a design):
- ctx.V: H x W value channel of the HSV image formed by the first three principal components (scaled to [0, 1])
- ctx.pcs: H x W x 10 first ten principal components, standardised
- ctx.bands: H x W x B all spectral bands, standardised
- ctx.orientation: H x W gradient direction of ctx.V in degrees
- ctx.H, ctx.W; ctx.rng: a seeded numpy Generator

## Fitness (maximised, 0 to 100), computed on {n_scenes} scenes ({names}) and averaged.
On each scene, 10% of the labelled pixels of each class form a training split; the rest is never used during the
search. Inside the training split: a stratified 75/25 pixel split gives OA_val and macro F1 mF1_val (the SVM is
trained on the regions that hold the 75% pixels, each region taking the majority label of those pixels); and a
random 25% of the design's regions that hold training pixels are held out whole and predicted by an SVM trained on
the other regions, giving OA_grp. F = (OA_val + OA_grp + 100*mF1_val) / 3.
Small regions let a test pixel share a region with training pixels; OA_grp measures how well regions the
classifier has not seen are classified. Runtime limit: {stated} s per scene (the process is stopped at {stop} s).
Scene sizes: {sizes}.
"""

OPERATORS = {
    "E1": "## Operator E1 (explore): below is the current population. Write a design whose core idea differs from "
          "all of them.",
    "E2": "## Operator E2 (combine): below are two parents. Write a design that merges the strongest parts of both, "
          "guided by where each scores well or badly.",
    "M1": "## Operator M1 (refine): below is one parent. Change its structure to fix the weakest point shown in its "
          "feedback.",
    "M2": "## Operator M2 (tune): below is one parent. Change only PARAMS and CLASSIFIER; keep the code otherwise "
          "identical.",
}


def feedback(scenes: Dict[str, Dict[str, Any]]) -> str:
    lines = []
    for name, r in scenes.items():
        if r.get("error"):
            lines.append(f"  {name}: F=0 FAILED: {r['error']}")
        else:
            lines.append(f"  {name}: F={r['fitness']:.2f} OA_val={r['oa_val']:.2f} OA_grp={r['oa_grp']:.2f} "
                         f"mF1_val={r['mf1_val']:.3f} regions={r['regions']} mean_size={r['mean_size']:.1f}px "
                         f"train_purity={r['train_purity']:.1f}% time={r['seconds']:.0f}s")
    return "\n".join(lines)


def build(operator: str, shown: List[Dict[str, Any]], scenes: Dict[str, tuple], stated: float, stop: float) -> str:
    task = TASK.format(n_scenes=len(scenes), names=", ".join(scenes), stated=int(stated), stop=int(stop),
                       sizes=", ".join(f"{n} {h}x{w} ({b} bands)" for n, (h, w, b) in scenes.items()))
    title = "Design" if operator == "E1" else "Parent"
    body = "\n\n".join(f"### {title} (fitness {d['fitness']:.2f})\nFeedback per scene:\n{feedback(d['scenes'])}\n"
                       f"Code:\n```python\n{d['code'].strip()}\n```" for d in shown)
    return "\n\n".join([ROLE, task, OPERATORS[operator], body]) + "\n"


def extract_code(reply: str) -> str:
    """The Python file in a reply, with or without a code fence."""
    blocks = re.findall(r"```(?:python)?[ \t]*\n(.*?)```", reply, re.S)
    return (max(blocks, key=len) if blocks else reply).strip() + "\n"
