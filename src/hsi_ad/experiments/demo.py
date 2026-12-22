"""Every paradigm on a small synthetic scene with small budgets. The numbers mean nothing; it shows
that the installation works. HED is replaced by smoothed gradients, so no weights are needed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ..data.datasets import synthetic_scene
from ..utils import load_config
from . import edge_detection, region_growing, thresholding, watershed
from .report import report
from .workspace import Workspace


def small_configs():
    protocol = load_config("protocol")
    protocol["splits"]["test_runs"] = 6
    protocol["svm"].update(C_exponents=[0, 6, 3], gamma_exponents=[-6, 0, 3], folds=3)
    mlt, ws, ed, rg = (load_config(p) for p in ("thresholding", "watershed", "edge_detection", "region_growing"))
    mlt["levels"], mlt["hla"]["runs"], mlt["design_score"]["abc_runs"] = [3], 2, 3
    mlt["design_space"]["MCN"] = [5, 10, 15, 20, 30]
    mlt["design_space"]["CS"] = [10, 14, 20, 24, 30]
    ws["design_space"].update(sigma=[0.0, 1.0, 2.0, 3.0], h=[0.03, 0.07, 0.15, 0.30], c=[0.0, 0.01], A=[0, 10, 20, 50])
    ws["hla"]["runs"] = ed["hla"]["runs"] = 3
    rg["doe"]["plans"], rg["test"]["block_draws"] = ["grid"], 3
    rg["baseline"]["goa"].update(grasshoppers=3, iterations=2)
    return protocol, mlt, ws, ed, rg


def fake_side_outputs(w: Workspace, folder: Path) -> None:
    g = ndi.gaussian_gradient_magnitude(w.prepared.scores[..., 0], 1.0)
    side = np.stack([ndi.gaussian_filter(g / g.max(), s) for s in (0, 1, 2, 3, 4)])
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "hed_caffe.npz", side=side)


def demo(out="results") -> None:
    protocol, mlt, wsc, ed, rg = small_configs()
    out = Path(out) / "demo"
    w = Workspace("synthetic", out=out, protocol=protocol, scene=synthetic_scene())
    fake_side_outputs(w, w.folder("edge_detection"))
    for module, cfg in ((thresholding, mlt), (watershed, wsc), (edge_detection, ed)):
        module.tune(w, cfg)
        module.test(w, cfg)
    region_growing.tune_goa(w, rg)
    region_growing.tune_doe([w], rg, out)
    region_growing.test(w, rg, out)
    for p in ("thresholding", "watershed", "edge_detection", "region_growing"):
        report(p, out)
