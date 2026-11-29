"""Experiment runner: paradigm x dataset x split x method x run seed (scope items 1-4).

For every split the tuning methods (DoE opponents and HLAs) see only the inner-train / validation
masks of the 70% training split and are capped at the strand's budget. The configuration each
one returns is then evaluated on the 30% test split for every run seed. One JSON line is written
per (split, method, run seed), so the 5 x 10 grid of the multi-split protocol can be rebuilt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from ..core.budget import Budget
from ..core.fitness import evaluate_on_test, validation_objective
from ..core.pipeline import get_pipeline
from ..core.search_space import SearchSpace
from ..data.datasets import load_scene
from ..data.splits import block_split, inner_split, per_class_split, stratified_split
from ..hla.optimisers import HLA_METHODS
from ..lla.doe import DOE_METHODS
from ..utils import NpEncoder, load_strand_config, load_yaml, CONFIG_DIR

# HLA name in the strand config -> optimiser in hsi_ad.hla.optimisers
HLA_ALIASES = {"ws_ga": "meta_ga", "pso_benchmark": "pso"}


def strand_methods(cfg: Dict[str, Any]) -> List[str]:
    return ["baseline"] + list(cfg.get("doe", [])) + [m for m in cfg.get("hla", {}) if m != "llm"]


def budget_for(cfg: Dict[str, Any], k: Optional[int] = None) -> int:
    return int(cfg["budget"])


def tune(method: str, pipe, cfg, objective, limit: int, seed: int):
    """Return (config, budget summary) for one tuning method."""
    if method == "baseline":
        return pipe.default_config(), {"limit": 0, "used": 0}
    space, defaults = pipe.space, pipe.default_config()
    obj = objective
    if method == "pso_benchmark":
        space = pipe.pso_space()
        obj = lambda c: objective({**defaults, **c})     # noqa: E731  other factors stay at defaults
    budget = Budget(obj, limit, cost_fn=lambda c: pipe.evaluation_cost({**defaults, **c}))
    rng = np.random.default_rng(seed)
    if method in DOE_METHODS:
        kw = {"levels": cfg.get("grid_search_levels")} if method == "grid" else {}
        DOE_METHODS[method](budget, space, rng, **kw)
    else:
        params = dict(cfg["hla"].get(method, {}))
        params.pop("kind", None)
        params.pop("params", None)
        HLA_METHODS[HLA_ALIASES.get(method, method)](budget, space, rng, **params)
    best = {**defaults, **budget.best.config} if budget.best else defaults
    return best, budget.summary()


def make_split(kind: str, gt: np.ndarray, seed: int, protocol: Dict[str, Any]):
    if kind == "stratified":
        return stratified_split(gt, protocol["split"]["train_fraction"], seed)
    if kind == "block":
        sc = protocol["spatial_check"]
        return block_split(gt, sc["block_size"], sc["train_fraction"], seed)
    if kind == "bridging":
        return per_class_split(gt, protocol["bridging"]["per_class"], seed)
    raise ValueError(kind)


def run(paradigm: str, dataset: str, methods: Optional[Iterable[str]] = None, data_dir: str = "data/raw",
        out_dir: str = "results", split_kind: str = "stratified", split_seeds: Optional[List[int]] = None,
        run_seeds: Optional[List[int]] = None, k: Optional[int] = None, budget_override: Optional[int] = None,
        cfg: Optional[Dict[str, Any]] = None, scene=None) -> Path:
    cfg = cfg or load_strand_config(paradigm)
    protocol = load_yaml(CONFIG_DIR / "protocol.yaml")
    scene = scene or load_scene(dataset, data_dir)
    split_seeds = split_seeds if split_seeds is not None else protocol["split"]["split_seeds"]
    run_seeds = run_seeds if run_seeds is not None else protocol["split"]["run_seeds"]
    methods = list(methods or strand_methods(cfg))
    kwargs = {"k": k} if paradigm == "thresholding" else {}
    pipe = get_pipeline(paradigm, cfg) if not kwargs else type(get_pipeline(paradigm, cfg))(cfg, **kwargs)
    k = getattr(pipe, "k", None)
    limit = budget_override or budget_for(cfg, k)

    out = Path(out_dir) / paradigm
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{dataset}_{split_kind}{'' if k is None else f'_k{k}'}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        for s in split_seeds:
            split = make_split(split_kind, scene.gt, s, protocol)
            split.save(out / f"{dataset}_{split_kind}_split{s}.npz")
            inner = inner_split(scene.gt, split, protocol["split"]["inner_train_fraction"], protocol["split"]["inner_seed"])
            objective = validation_objective(pipe, scene.cube, scene.gt, inner.train, inner.test, seed=s)
            for method in methods:
                t0 = time.time()
                config, summary = tune(method, pipe, cfg, objective, limit, seed=s)
                tune_s = time.time() - t0
                for r in run_seeds:
                    m = evaluate_on_test(pipe, scene.cube, scene.gt, config, split.train, split.test, seed=r)
                    rec = {"paradigm": paradigm, "dataset": dataset, "split_kind": split_kind, "split_seed": s,
                           "method": method, "run_seed": r, "k": k, "config": config, "budget": summary,
                           "tune_seconds": tune_s, "metrics": m}
                    f.write(json.dumps(rec, cls=NpEncoder) + "\n")
                    f.flush()
                print(f"[{paradigm}/{dataset}/split{s}] {method:<14} OA={m['oa']:.4f}  "
                      f"budget used {summary.get('used', 0)}/{summary.get('limit', 0)}")
    return path
