"""Experiments of Ch. 10: MRG-ASVM, the four DoE plans and the LLM designs (LLM-MRG)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import ndimage as ndi

from ..data.splits import block_split
from ..doe.plans import PLANS
from ..hla.llm import evolve
from ..hla.llm.clients import CLIENTS
from ..paradigms.region_growing import harness as rg
from ..paradigms.region_growing.goa import select_features
from ..evaluation.metrics import accuracy
from ..utils import load_json, save_json

DESIGNS = Path(rg.__file__).parent / "designs"
THESIS_SMAC = "DoE smac, thesis design"


def source(name: str) -> str:
    """Code of a design: a name in ``designs/`` or the path of a .py file."""
    path = Path(name) if str(name).endswith(".py") else DESIGNS / f"{name}.py"
    return path.read_text(encoding="utf-8")


def _doe_design(config: Dict[str, Any]):
    kernel = config["kernel"]
    clf = {"kernel": "linear", "C": config["C"]} if kernel == "linear" else {
        "kernel": "rbf", "C": config["C"], "gamma": f"{kernel.split('_')[1]}*scale"}
    return {"T_I": config["T_I"], "T_O": config["T_O"], "grid": config["grid"], "nbins": 256,
            "features": config["features"]}, clf


class _DoEFitness:
    """Mean fitness over the scenes. Regions and features are shared by configurations that differ
    only in the classifier."""

    def __init__(self, spaces, cfg):
        self.spaces, self.cfg = spaces, cfg
        self.module, self.kept, self.cache = rg.load_design(source(cfg["baseline"]["design"])), {}, {}

    def segmented(self, ws, params):
        key = (ws.dataset, *params.values())
        if key not in self.kept:
            self.kept = {k: v for k, v in self.kept.items() if k[0] != ws.dataset}      # one per scene
            seg = rg.Segmented(self.module, rg.Context(ws.prepared, min_grid=1), params)
            features = seg.features(ws.design_mask)
            seg.features = lambda mask: features
            self.kept[key] = seg
        return self.kept[key]

    def __call__(self, config) -> float:
        key = tuple(config.values())
        if key not in self.cache:
            params, clf = _doe_design(config)
            self.cache[key] = float(np.mean([rg.fitness(self.segmented(ws, params), ws.gt, ws.design_mask,
                                                        self.cfg["fitness"], clf)["fitness"] for ws in self.spaces]))
        return self.cache[key]


def tune_doe(spaces: List, cfg: Dict[str, Any], out: Path) -> None:
    """The four DoE plans, scored on all scenes with the fitness of the LLM search."""
    d = cfg["doe"]
    for plan in d["plans"]:
        path = out / "region_growing" / f"doe_{plan}.json"
        if path.exists():
            continue
        runs = PLANS[plan](d["levels"], d["default"], _DoEFitness(spaces, cfg))
        best = max(runs, key=lambda r: r["fitness"])
        save_json(path, {"best": best, "runs": runs})
        print(f"DoE {plan}: F = {best['fitness']:.2f}  {best['config']}", flush=True)


def tune_goa(ws, cfg: Dict[str, Any]) -> None:
    """Feature subset of MRG-ASVM, chosen on the design split."""
    path = ws.folder("region_growing") / "goa.json"
    if path.exists():
        return
    module = rg.load_design(source(cfg["baseline"]["design"]))
    seg = rg.Segmented(module, rg.Context(ws.prepared))
    row_of, x = seg.features(ws.design_mask)
    rows, y = rg.region_majority(row_of[seg.regions[ws.design_mask]], ws.gt[ws.design_mask])
    seed = ws.rng_seeds(1, 500)[0]
    mask = select_features(x[rows], y, module.CLASSIFIER, seed=seed, **cfg["baseline"]["goa"])
    save_json(path, {"seed": seed, "kept": int(mask.sum()), "features": len(mask), "mask": np.flatnonzero(mask)})


def llm_search(spaces: List, cfg: Dict[str, Any], out: Path, index: int, client=None, model=None) -> Dict[str, Any]:
    """One LLM search over all scenes; returns its best design."""
    c = cfg["llm"]
    log = out / "region_growing" / f"llm_search_{index}"
    scenes = {ws.dataset: ws.scene.cube.shape for ws in spaces}

    def evaluate(code):
        return {ws.dataset: rg.evaluate_isolated(code, ws.prepared, ws.design_mask, cfg["fitness"], c["seed"])
                for ws in spaces}

    for ws in spaces:                       # computed once here, inherited by the worker processes
        ws.prepared.V, ws.prepared.pcs, ws.prepared.bands
    archive = evolve.search(CLIENTS[client or c["client"]](log, model or c["model"]), source(cfg["baseline"]["design"]),
                            evaluate, scenes, log, c["population"], c["offspring"], c["generations"],
                            c["first_cycle"], c["cycle"], c["stated_seconds"], cfg["fitness"]["stop_seconds"],
                            seed=c["seed"] + index)
    best = max(archive, key=lambda d: d["fitness"])
    (log / "best.py").write_text(best["code"], encoding="utf-8")
    return best


def _block_draws(ws, t: Dict[str, Any]) -> List:
    return [block_split(ws.gt, s, t["block_grid"], ws.protocol["splits"]["train_fraction"]) for s in range(t["block_draws"])]


def test(ws, cfg: Dict[str, Any], out: Path) -> None:
    """All designs on the 30 random splits and the 30 block draws."""
    t, rows = cfg["test"], []
    blocks = _block_draws(ws, t)
    base = rg.load_design(source(cfg["baseline"]["design"]))
    proposed = rg.load_design(source(t["proposed"])).CLASSIFIER

    def add(name, seg, classifier=None, columns=None):
        for kind, splits in (("random", ws.splits), ("block", blocks)):
            for r, m in enumerate(rg.test(seg, ws.gt, splits, ws.design_mask, classifier, columns)):
                rows.append({"method": name, "split": kind, "run": r, "regions": int(seg.regions.max()) + 1, **m})
        print(f"{ws.dataset} {name}: OA {np.mean([x['oa'] for x in rows if x['method'] == name and x['split'] == 'random']):.2f}",
              flush=True)

    def keep_features(seg):
        """The same features serve every split and classifier."""
        f = seg.features(ws.gt > 0)
        seg.features = lambda mask: f
        return seg

    mrg = keep_features(rg.Segmented(base, rg.Context(ws.prepared)))
    add("Baseline MRG", mrg)
    add("Baseline MRG, SVM of LLM-MRG", mrg, proposed)
    goa = ws.folder("region_growing") / "goa.json"
    if goa.exists():
        columns = np.array(load_json(goa)["mask"])
        add("MRG-ASVM", mrg, None, columns)
        add("MRG-ASVM, SVM of LLM-MRG", mrg, proposed, columns)
    for plan in cfg["doe"]["plans"]:
        path = out / "region_growing" / f"doe_{plan}.json"
        if path.exists():
            params, clf = _doe_design(load_json(path)["best"]["config"])
            add(f"DoE {plan}", keep_features(rg.Segmented(base, rg.Context(ws.prepared, min_grid=1), params)), clf)
    if t.get("thesis_smac"):
        params, clf = _doe_design(t["thesis_smac"])
        add(THESIS_SMAC, keep_features(rg.Segmented(base, rg.Context(ws.prepared, min_grid=1), params)), clf)
    for name in t["designs"]:
        label = "LLM-MRG" if name == t["proposed"] else Path(name).stem
        add(label, keep_features(rg.Segmented(rg.load_design(source(name)), rg.Context(ws.prepared))))
    save_json(ws.folder("region_growing") / "test.json", rows)


def controls(ws, cfg: Dict[str, Any]) -> None:
    """Where the accuracy of LLM-MRG comes from (Ch. 10, table of the control experiments).

    * No region growing: every pixel is its own region, with the same features and SVM
    * No coordinates: LLM-MRG without the repeated centroid coordinates
    * Nearest training pixel: its label is copied, and the image isn't used
    """
    t = cfg["test"]
    grown = rg.Segmented(rg.load_design(source("llm_mrg")), rg.Context(ws.prepared))
    row_of, x = grown.features(ws.gt > 0)
    # the last columns are (row, column) x coord_repeats and the region size
    n, k = x.shape[1], 2 * grown.params["coord_repeats"]
    no_coordinates = np.r_[0:n - 1 - k, n - 1]
    pixels = np.arange(ws.gt.size).reshape(ws.gt.shape)
    labelled = np.flatnonzero(ws.gt > 0)
    alone = np.asarray(grown.module.region_features(grown.ctx, pixels, labelled, grown.params), float)
    alone_row = -np.ones(ws.gt.size, np.int64)
    alone_row[labelled] = np.arange(len(labelled))

    def classify(regions, row, features, split, columns=None):
        rows, y = rg.region_majority(row[regions[split.train]], ws.gt[split.train])
        return rg.fit_predict(features, rows, y, grown.module.CLASSIFIER, columns)[row[regions[split.test & ~ws.design_mask]]]

    out = []
    for kind, splits in (("random", ws.splits), ("block", _block_draws(ws, t))):
        for r, s in enumerate(splits):
            test_px = s.test & ~ws.design_mask
            i, j = ndi.distance_transform_cdt(~s.train, "chessboard", return_indices=True)[1]
            labels = {"LLM-MRG": classify(grown.regions, row_of, x, s),
                      "No region growing": classify(pixels, alone_row, alone, s),
                      "No coordinates": classify(grown.regions, row_of, x, s, no_coordinates),
                      "Nearest training pixel": ws.gt[i, j][test_px]}
            out += [{"method": m, "split": kind, "run": r, **accuracy(ws.gt[test_px], p)} for m, p in labels.items()]
        print(f"{ws.dataset} {kind}: " + ", ".join(
            f"{m} {np.mean([q['oa'] for q in out if q['method'] == m and q['split'] == kind]):.2f}" for m in labels), flush=True)
    save_json(ws.folder("region_growing") / "controls.json", out)
