"""Experiments of the earlier version of Ch. 9: HED alone, TG-HED (Taguchi) and ILS-HED.
The thesis now uses edge_pool."""
from __future__ import annotations

import itertools
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from ..data.splits import inner_order, inner_split
from ..doe import l16, sn_smaller, taguchi
from ..evaluation.metrics import accuracy
from ..evaluation.stats import random_beats
from ..hla import DesignSpace, Gene, ils
from ..hla.search import selection_perturbation
from ..paradigms import edge_detection as edge
from ..paradigms.edge_detection.classical import settings_from_config
from ..regions import majority_vote
from ..seeding import edge_seeds
from ..utils import ROOT, load_json, save_json

METHODS = ("HED", "TG-HED", "ILS-HED")


def _maps(ws, cfg) -> edge.EdgeMaps:
    """HED runs once per scene; its side outputs are stored for each pipeline."""
    path = ws.folder("edge_detection") / f"hed_{cfg['hed']['pipeline']}.npz"
    if not path.exists():
        from ..paradigms.edge_detection.hed import side_outputs
        weights = Path(cfg["hed"]["weights"])
        weights = weights if weights.is_absolute() or weights.exists() else ROOT / weights
        side = side_outputs(ws.prepared.rgb_u8, weights, cfg["hed"]["pipeline"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, side=np.stack(side))
    return edge.EdgeMaps(list(np.load(path)["side"]), ws.prepared.pc1_u8, settings_from_config(cfg["detectors"]))


def _space(cfg) -> DesignSpace:
    return DesignSpace([Gene(n, list(range(len(v) + 1))) for n, v in settings_from_config(cfg["detectors"]).items()])


def _score_block(maps, fit, val, designs, C):
    out = []
    with threadpool_limits(1):
        for d in designs:
            t0, c = time.process_time(), maps.columns(d)
            model = edge.fit_fusion(fit[0][:, c], fit[1], C)
            out.append((edge.edge_loss(model.predict_proba(val[0][:, c])[:, 1], val[1]), time.process_time() - t0))
    return out


def tune(ws, cfg: Dict[str, Any], jobs: int = -1) -> None:
    folder = ws.folder("edge_detection")
    if (folder / "tuning.json").exists():
        return
    maps, space, gt, f = _maps(ws, cfg), _space(cfg), ws.gt, cfg["fusion"]
    ds = ws.protocol["design_split"]
    _, val = inner_split(gt, ws.design_mask, ds["inner_seed"], ds["inner_fraction"])
    first = inner_order(gt, ws.design_mask, ds["inner_seed"], ds["inner_fraction"])[0]
    a, b, y = edge.pairs(gt, first, f["pair_distance"])
    fit = edge.describe(maps.stack, a, b), y
    a, b, y = edge.pairs(gt, ws.design_mask, f["pair_distance"], involve=val)
    check = edge.describe(maps.stack, a, b), y

    designs = list(itertools.product(*(range(n) for n in space.sizes)))
    index = {d: i for i, d in enumerate(designs)}
    blocks = np.array_split(np.arange(len(designs)), 56)
    light = _Columns(maps)
    parts = Parallel(n_jobs=jobs)(delayed(_score_block)(light, fit, check, [designs[i] for i in b], f["C"]) for b in blocks)
    loss, seconds = np.array([r for p in parts for r in p]).T
    order = np.sort(loss)

    def rank(v):
        return int(np.searchsorted(order, v - 1e-12)) + 1

    def entry(d):
        return {"design": list(d), "loss": loss[index[d]], "rank": rank(loss[index[d]])}

    base = cfg["baseline"]["factors"]
    t = taguchi(base, lambda v: [loss[index[tuple(v[g.name] for g in space.genes)]]], sn_smaller, l16())
    tg = tuple(t.design[g.name] for g in space.genes)
    out = {"optimum": order[0], "designs": len(designs), "seconds_all": seconds.sum(),
           "pairs": {"inner": [len(fit[1]), int(fit[1].sum())], "validation": [len(check[1]), int(check[1].sum())]},
           "HED": entry((0,) * len(space)),
           "TG-HED": {**entry(tg), "effects": t.effects, "runs": t.runs,
                      "p_random_better": random_beats(rank(loss[index[tg]]) - 1, len(designs), len(t.runs))}}
    results = []
    for seed in edge_seeds(ws.dataset, cfg["hla"]["runs"], ws.seeds["master_seed"]):
        t0, charged = time.process_time(), {}

        def score(d, _rng):
            charged[d] = seconds[index[d]]
            return loss[index[d]]

        r = ils(space, score, np.random.default_rng(seed), perturb=selection_perturbation, **cfg["hla"]["ils"])
        results.append({"seed": seed, **entry(r.design), "scored": r.scored, "iterations": r.iterations,
                        "history": r.history, "seconds": time.process_time() - t0 + sum(charged.values())})
    best = min(results, key=lambda r: r["loss"])
    out["ILS-HED"] = {**{k: best[k] for k in ("design", "loss", "rank", "seed")}, "runs": results,
                      "hits": sum(r["rank"] == 1 for r in results),
                      "p_random_hit": random_beats(1, len(designs), round(np.mean([r["scored"] for r in results])))}
    print(f"{ws.dataset}: loss HED {out['HED']['loss']:.4f}, TG-HED {out['TG-HED']['loss']:.4f}, "
          f"ILS-HED {best['loss']:.4f} (optimum {order[0]:.4f})", flush=True)
    save_json(folder / "tuning.json", out)


class _Columns:
    """The column lookup of EdgeMaps without the maps, cheap to send to the workers."""

    def __init__(self, maps):
        self.n_side, self.index = maps.n_side, maps.index

    columns = edge.EdgeMaps.columns


def test(ws, cfg: Dict[str, Any]) -> None:
    maps, gt, f = _maps(ws, cfg), ws.gt, cfg["fusion"]
    tuned, rows = load_json(ws.folder("edge_detection") / "tuning.json"), []
    for r, split in enumerate(ws.splits):
        labels, keep = ws.pixel_labels[r], split.test & ~ws.design_mask
        rows.append({"method": "SVM (pixels)", "run": r, **accuracy(gt[keep], labels[keep])})
        a, b, y = edge.pairs(gt, split.order, f["pair_distance"])
        x = edge.describe(maps.stack, a, b)
        idx = split.test_order[~ws.design_mask.ravel()[split.test_order]]
        sample = np.zeros(gt.size, bool)
        sample[np.random.default_rng(r).choice(idx, max(2, int(f["test_pixel_share"] * len(idx))), replace=False)] = True
        a, b, yt = edge.pairs(gt, sample.reshape(gt.shape), f["pair_distance"])
        xt = edge.describe(maps.stack, a, b)
        for m in METHODS:
            c = maps.columns(tuned[m]["design"])
            model = edge.fit_fusion(x[:, c], y, f["C"])
            regions = edge.catchment_basins(edge.fused_map(maps.stack[..., c], model))
            voted = majority_vote(regions, labels)
            rows.append({"method": m, "run": r, "loss": edge.edge_loss(model.predict_proba(xt[:, c])[:, 1], yt),
                         "regions": int(regions.max()) + 1, **accuracy(gt[keep], voted[keep])})
    save_json(ws.folder("edge_detection") / "test.json", rows)
