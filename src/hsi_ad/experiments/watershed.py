"""Experiments of Ch. 8: WS (Taguchi), PSO-WS and GA-WS.

The transform is deterministic, so every distinct design is scored and timed once in advance. The
searches run on this table and are charged the measured CPU time of every design they score.
"""
from __future__ import annotations

import itertools
import time
from typing import Any, Dict

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from ..doe import l16, sn_smaller, taguchi
from ..evaluation.metrics import accuracy, mse_psnr
from ..evaluation.stats import random_beats
from ..hla import DesignSpace, ga, pso
from ..paradigms import watershed as wst
from ..regions import majority_vote, reconstruct
from ..seeding import watershed_seeds
from ..utils import load_json, save_json

METHODS = ("WS", "PSO-WS", "GA-WS")


def _score_gradient(p, spec, sigma, g, m):
    """All designs that share one gradient image: (time to build it, scores, times)."""
    with threadpool_limits(1):
        t0 = time.process_time()
        grad = wst.gradient_image(p["gradient"], sigma, g, m)
        built = time.process_time() - t0
        shape = (len(spec["h"]), len(spec["c"]), len(spec["A"]))
        scores, seconds = np.empty(shape), np.empty(shape)
        for i, h in enumerate(spec["h"]):
            t0 = time.process_time()
            marks = wst.markers(grad, h)
            t_marks = time.process_time() - t0
            for j, l in itertools.product(range(shape[1]), range(shape[2])):
                t0 = time.process_time()
                scores[i, j, l] = wst.global_score(wst.flood(grad, marks, spec["c"][j], spec["A"][l]),
                                                   p["features"], p["weights"])
                seconds[i, j, l] = t_marks + time.process_time() - t0
    return built, scores, seconds


class Table:
    """Global score and CPU time of every design; designs that differ only in an unused m share an entry."""

    def __init__(self, ws, cfg, jobs: int = -1):
        self.spec, self.space = cfg["design_space"], DesignSpace.from_config(cfg["design_space"])
        path = ws.folder("watershed") / "all_designs.npz"
        ns, ng, nm = (len(self.spec[k]) for k in ("sigma", "g", "m"))
        if not path.exists():
            p = {"gradient": ws.prepared.gradient, "features": ws.prepared.features, "weights": ws.prepared.feature_weights}
            keys = [(s, g, m) for s in range(ns) for g in range(ng)
                    for m in range(1 if self.spec["g"][g] in wst.PC1_OPERATORS else nm)]
            parts = Parallel(n_jobs=jobs)(delayed(_score_gradient)(
                p, self.spec, self.spec["sigma"][s], self.spec["g"][g], self.spec["m"][m]) for s, g, m in keys)
            shape = (ns, ng, nm) + parts[0][1].shape
            score, seconds, build = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape[:3], np.nan)
            for (s, g, m), (b, sc, se) in zip(keys, parts):
                build[s, g, m], score[s, g, m], seconds[s, g, m] = b, sc, se
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, score=score, seconds=seconds, build=build)
        z = np.load(path)
        self.scores, self.seconds, self.build = z["score"], z["seconds"], z["build"]
        self.sorted = np.sort(self.scores[~np.isnan(self.scores)])
        self.size, self.optimum = len(self.sorted), float(self.sorted[0])

    def key(self, d):
        return (d[0], d[1], 0) + tuple(d[3:]) if self.spec["g"][d[1]] in wst.PC1_OPERATORS else tuple(d)

    def score(self, d) -> float:
        return float(self.scores[self.key(d)])

    def rank(self, score: float) -> int:
        return int(np.searchsorted(self.sorted, score - 1e-12)) + 1

    def hits(self) -> int:
        return int((self.sorted <= self.optimum + 1e-12).sum())


def tune(ws, cfg: Dict[str, Any]) -> None:
    path = ws.folder("watershed") / "tuning.json"
    if path.exists():
        return
    table, runs = Table(ws, cfg), cfg["hla"]["runs"]
    space, base = table.space, cfg["baseline"]
    t = taguchi(base["factors"], lambda v: [table.score(space.encode({**v, **base["fixed"]}))], sn_smaller, l16())
    design = {**t.design, **base["fixed"]}
    gs = table.score(space.encode(design))
    rank = table.rank(gs)
    out = {"optimum": table.optimum, "designs": table.size, "WS": {
        "design": design, "score": gs, "rank": rank, "effects": t.effects, "runs": t.runs,
        "p_random_better": random_beats(rank - 1, table.size, len(t.runs))}}
    seeds = iter(watershed_seeds(ws.dataset, runs, ws.seeds["master_seed"]))
    for name, search, params in (("PSO-WS", pso, cfg["hla"]["pso"]), ("GA-WS", ga, cfg["hla"]["ga"])):
        results = []
        for _ in range(runs):
            seed, t0, charged, built = next(seeds), time.process_time(), {}, {}

            def score(d, _rng):
                k = table.key(d)
                charged[k], built[k[:3]] = table.seconds[k], table.build[k[:3]]
                return table.scores[k]

            r = search(space, score, np.random.default_rng(seed), **params)
            results.append({"seed": seed, "design": space.decode(r.design), "score": r.score, "rank": table.rank(r.score),
                            "scored": len(charged), "iterations": r.iterations, "history": r.history,
                            "seconds": time.process_time() - t0 + sum(charged.values()) + sum(built.values())})
        best = min(results, key=lambda r: r["score"])
        out[name] = {"design": best["design"], "score": best["score"], "rank": best["rank"], "seed": best["seed"],
                     "hits": sum(r["rank"] == 1 for r in results), "runs": results,
                     "p_random_hit": random_beats(table.hits(), table.size, round(np.mean([r["scored"] for r in results])))}
        print(f"{ws.dataset} {name}: {best['design']}  GS {best['score']:.6f} (optimum {table.optimum:.6f})", flush=True)
    save_json(path, out)


def test(ws, cfg: Dict[str, Any]) -> None:
    tuned, image, rows = load_json(ws.folder("watershed") / "tuning.json"), ws.prepared.pc1_u8, []
    for m in METHODS:
        regions = wst.segment(ws.prepared.gradient, tuned[m]["design"])
        fixed = {"score": wst.global_score(regions, ws.prepared.features, ws.prepared.feature_weights),
                 "regions": int(regions.max()) + 1, **mse_psnr(image, reconstruct(regions, image))}
        for r, split in enumerate(ws.splits):
            labels = majority_vote(regions, ws.pixel_labels[r])
            rows.append({"method": m, "run": r, **fixed, **accuracy(ws.gt[split.test], labels[split.test])})
    save_json(ws.folder("watershed") / "test.json", rows)
