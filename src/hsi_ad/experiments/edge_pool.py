"""Experiments of Ch. 9: HED (the Taguchi baseline) and ILS-HED. Both fuse the HED network with one
of 98 classical detectors; the objective is the F-score on pairs of labelled pixels."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from threadpoolctl import threadpool_limits

from ..data.splits import inner_order, inner_split
from ..evaluation.metrics import accuracy
from ..evaluation.stats import random_beats
from ..paradigms import edge_detection as edge
from ..paradigms.edge_detection import pool
from ..regions import majority_vote
from ..utils import ROOT, load_json, save_json

METHODS = ("HED", "ILS-HED")
SIDE = 5


def _stack(ws, cfg) -> np.ndarray:
    """The five side outputs, then one binary map per configuration of the pool."""
    path = ws.folder("edge_pool") / f"hed_{cfg['hed']['pipeline']}.npz"
    if not path.exists():
        from ..paradigms.edge_detection.hed import side_outputs
        weights = Path(cfg["hed"]["weights"])
        weights = weights if weights.is_absolute() or weights.exists() else ROOT / weights
        side = side_outputs(ws.prepared.rgb_u8, weights, cfg["hed"]["pipeline"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, side=np.stack(side))
    maps = [pool.detect(c, ws.prepared.pc1_u8) for c in pool.configurations(cfg["pool"])]
    return np.stack(list(np.load(path)["side"]) + maps, axis=-1).astype(np.float64)


def _columns(index, design):
    return list(range(SIDE)) + [SIDE + index[tuple(design)]]


def tune(ws, cfg: Dict[str, Any]) -> None:
    folder = ws.folder("edge_pool")
    if (folder / "tuning.json").exists():
        return
    gt, f, ds = ws.gt, cfg["fusion"], ws.protocol["design_split"]
    designs = pool.configurations(cfg["pool"])
    index, stack = {c: i for i, c in enumerate(designs)}, _stack(ws, cfg)
    _, val = inner_split(gt, ws.design_mask, ds["inner_seed"], ds["inner_fraction"])
    first = inner_order(gt, ws.design_mask, ds["inner_seed"], ds["inner_fraction"])[0]
    a, b, y = edge.pairs(gt, first, f["pair_distance"])
    x = edge.describe(stack, a, b)
    a, b, yv = edge.pairs(gt, ws.design_mask, f["pair_distance"], involve=val)
    xv = edge.describe(stack, a, b)

    def evaluate(design):
        t0, k = time.process_time(), _columns(index, design)
        model = edge.fit_fusion(x[:, k], y, f["C"])
        return pool.f_score(model.predict_proba(xv[:, k])[:, 1], yv), time.process_time() - t0

    with threadpool_limits(1):
        F, seconds = np.array([evaluate(c) for c in designs]).T
    n = len(designs)

    def score(c):
        return float(F[index[c]])

    def entry(c):
        return {"design": list(c), "F": score(c), "rank": int((F > score(c) + 1e-12).sum()) + 1}

    def cost(cs):
        return float(sum(seconds[index[c]] for c in cs))

    tg, family, trials = pool.taguchi(cfg["pool"], score)
    base, runs = entry(tg), []
    for seed in ws.rng_seeds(cfg["hla"]["runs"], 450):
        r = pool.ils(cfg["pool"], score, np.random.default_rng(seed), **cfg["hla"]["ils"])
        runs.append({"seed": seed, **entry(r.configuration), "scored": len(r.scored),
                     "iterations": len(r.history) - 1, "history": r.history,
                     "seconds": cost(r.scored)})
    best, optima = max(runs, key=lambda r: r["F"]), int((F > F.max() - 1e-12).sum())
    scored = float(np.mean([r["scored"] for r in runs]))
    save_json(folder / "tuning.json", {
        "pairs": {"inner": [len(y), int(y.sum())], "validation": [len(yv), int(yv.sum())]},
        "HED": {**base, "family_sn": family, "trials": trials, "seconds": cost(r["design"] for r in trials),
                "p_random_better": random_beats(base["rank"] - 1, n, len(trials))},
        "ILS-HED": {**{k: best[k] for k in ("design", "F", "rank", "seed")}, "runs": runs, "scored": scored,
                    "hits": sum(r["rank"] == 1 for r in runs), "p_random_hit": random_beats(optima, n, round(scored))},
        "pool": {"configurations": designs, "F": F, "seconds": float(seconds.sum())}})
    print(f"{ws.dataset}: F-score HED {base['F']:.4f} (rank {base['rank']}), "
          f"ILS-HED {best['F']:.4f} (rank {best['rank']} of {n})", flush=True)


def test(ws, cfg: Dict[str, Any]) -> None:
    gt, f, stack = ws.gt, cfg["fusion"], _stack(ws, cfg)
    index = {c: i for i, c in enumerate(pool.configurations(cfg["pool"]))}
    tuned, rows = load_json(ws.folder("edge_pool") / "tuning.json"), []
    for r, split in enumerate(ws.splits):
        labels, keep = ws.pixel_labels[r], split.test & ~ws.design_mask
        rows.append({"method": "SVM (pixels)", "run": r, **accuracy(gt[keep], labels[keep])})
        a, b, y = edge.pairs(gt, split.order, f["pair_distance"])
        x = edge.describe(stack, a, b)
        idx = split.test_order[~ws.design_mask.ravel()[split.test_order]]
        sample = np.zeros(gt.size, bool)
        sample[np.random.default_rng(r).choice(idx, max(2, int(f["test_pixel_share"] * len(idx))), replace=False)] = True
        a, b, yt = edge.pairs(gt, sample.reshape(gt.shape), f["pair_distance"])
        xt = edge.describe(stack, a, b)
        for m in METHODS:
            k = _columns(index, tuned[m]["design"])
            model = edge.fit_fusion(x[:, k], y, f["C"])
            regions = edge.catchment_basins(edge.fused_map(stack[..., k], model))
            voted = majority_vote(regions, labels)
            rows.append({"method": m, "run": r, "F": pool.f_score(model.predict_proba(xt[:, k])[:, 1], yt),
                         "regions": int(regions.max()) + 1, **accuracy(gt[keep], voted[keep])})
    save_json(ws.folder("edge_pool") / "test.json", rows)
