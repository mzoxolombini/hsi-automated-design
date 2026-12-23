"""Experiments of Ch. 7: ABC (Taguchi), ILSABC and GAABC on K = 3, 4, 7 and 9."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..doe import l16, sn_larger, taguchi
from ..evaluation.metrics import accuracy, mse_psnr
from ..hla import DesignSpace, ga, ils
from ..paradigms import thresholding as mlt
from ..regions import connected_regions, majority_vote, reconstruct
from ..seeding import threshold_seeds
from ..utils import load_json, save_json

METHODS = ("ABC", "ILSABC", "GAABC")
SEED_RANGE = 2 ** 63 - 1


def tune(ws, cfg: Dict[str, Any]) -> None:
    P, S = mlt.cumulative(ws.prepared.pc1_u8)
    space, base, runs = DesignSpace.from_config(cfg["design_space"]), cfg["baseline"], cfg["hla"]["runs"]
    n_abc = cfg["design_score"]["abc_runs"]
    for k in cfg["levels"]:
        path = ws.folder("thresholding") / f"tuning_k{k}.json"
        if path.exists():
            continue
        first, ils_seeds, ga_seeds, _ = threshold_seeds(ws.seeds["master_seed"], ws.dataset, k, runs)
        rng = np.random.default_rng(first)

        def respond(levels):
            d = {**levels, **base["fixed"]}
            return [mlt.abc(P, S, k, d, s)[1] for s in rng.integers(0, SEED_RANGE, base["repeats"], dtype=np.uint64)]

        t = taguchi(base["factors"], respond, sn_larger, l16())
        out = {"ABC": {"design": {**t.design, **base["fixed"]}, "seed": first, "effects": t.effects, "runs": t.runs}}

        def score(d, _):
            """Minus the best Kapur entropy of the ABC runs. Their seeds have a generator of their own,
            started from the run's seed."""
            return -mlt.best_of_runs(P, S, k, space.decode(d), draws.integers(0, SEED_RANGE, n_abc, dtype=np.uint64))[0]

        def cost(d):
            v = space.decode(d)
            return v["CS"] * v["MCN"]

        for name, search, seeds in (("ILSABC", ils, ils_seeds), ("GAABC", ga, ga_seeds)):
            params, results = cfg["hla"]["ils" if search is ils else "ga"], []
            for seed in seeds:
                rng = np.random.default_rng(seed)
                draws = np.random.default_rng(rng.integers(0, SEED_RANGE))
                r = search(space, score, rng, cost=cost, **params)
                results.append({"seed": seed, "design": space.decode(r.design), "kapur": -r.score,
                                "cost": cost(r.design), "scored": r.scored, "iterations": r.iterations})
            best = min(results, key=lambda r: (-r["kapur"], r["cost"]))        # ties: cheaper, then earliest
            out[name] = {"design": best["design"], "seed": best["seed"], "runs": results}
            print(f"{ws.dataset} K={k} {name}: {best['design']}  Kapur {best['kapur']:.4f}", flush=True)
        save_json(path, out)


def test(ws, cfg: Dict[str, Any]) -> None:
    image = ws.prepared.pc1_u8
    P, S = mlt.cumulative(image)
    rows = []
    for k in cfg["levels"]:
        tuned = load_json(ws.folder("thresholding") / f"tuning_k{k}.json")
        abc_seeds = threshold_seeds(ws.seeds["master_seed"], ws.dataset, k, 1)[3]   # shared by the three designs
        for m in METHODS:
            for r, (split, seed) in enumerate(zip(ws.splits, abc_seeds)):
                t, f = mlt.abc(P, S, k, tuned[m]["design"], seed)
                classes = mlt.apply_thresholds(image, t)
                regions = connected_regions(classes)
                labels = majority_vote(regions, ws.pixel_labels[r])
                rows.append({"K": k, "method": m, "run": r, "seed": seed, "thresholds": t, "kapur": f,
                             "regions": int(regions.max()) + 1, **mse_psnr(image, reconstruct(classes, image)),
                             **accuracy(ws.gt[split.test], labels[split.test])})
    save_json(ws.folder("thresholding") / "test.json", rows)
