"""The design contract, the enforced growth rule, the fitness and the test of a design (Ch. 10).

A design is a Python module with DESCRIPTION, PARAMS, CLASSIFIER, segment(ctx, params) and
region_features(ctx, regions, rows, params). It sees unlabelled data only. ``segment`` must return,
unchanged, a region map produced by ``ctx.grow``; anything else scores zero.
"""
from __future__ import annotations

import multiprocessing as mp
import time
import traceback
import types
import warnings
from typing import Any, Dict, Optional

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC

from ...data.splits import inner_split
from ...evaluation.metrics import accuracy
from ...regions import relabel
from . import rglib


# Iteration limit of the linear SVM. Not stated in the thesis: without a limit, a linear SVM with a
# large C on thousands of regions may not finish. Set to -1 for no limit.
LINEAR_SVM_ITERATIONS = 200_000


class RuleError(ValueError):
    """The design broke the design contract or the growth rule."""


class Context:
    """What a design sees. ``min_grid`` is 2 for LLM designs; the DoE plans may also use 1 cell."""

    def __init__(self, prepared, seed: int = 0, min_grid: int = 2):
        self.V, self.pcs, self.bands = prepared.V, prepared.pcs, prepared.bands
        self.orientation = rglib.orientation(self.V)
        self.H, self.W = self.V.shape
        self.rng, self.lib = np.random.default_rng(seed), rglib
        self._min_grid, self._grown = min_grid, []

    def grow(self, space, units=None, T_I=0.04, T_O=10.0, grid=3, nbins=256, seed_value=None, orient=None,
             use_orientation=True):
        if not use_orientation or not 0 < T_O < 180:
            raise RuleError("the orientation test may not be switched off")
        if int(grid) < self._min_grid:
            raise RuleError(f"the grid needs at least {self._min_grid} x {self._min_grid} cells")
        out = rglib.grow(space, units, float(T_I), float(T_O), int(grid), int(nbins), seed_value, orient)
        self._grown.append(out.copy())
        return out


def load_design(source: str) -> types.ModuleType:
    module = types.ModuleType("design")
    exec(compile(source, "<design>", "exec"), module.__dict__)
    missing = [n for n in ("DESCRIPTION", "PARAMS", "CLASSIFIER", "segment", "region_features") if not hasattr(module, n)]
    if missing:
        raise RuleError(f"the design does not define {', '.join(missing)}")
    return module


class Segmented:
    """Regions of one design on one scene; features are computed on request and kept."""

    def __init__(self, module, ctx: Context, params: Optional[Dict[str, Any]] = None):
        self.module, self.ctx, self.params = module, ctx, dict(module.PARAMS if params is None else params)
        raw = np.asarray(module.segment(ctx, self.params))
        if not any(raw.shape == g.shape and np.array_equal(raw, g) for g in ctx._grown):
            raise RuleError("segment must return the region map of ctx.grow unchanged")
        self.regions = relabel(raw)

    def features(self, mask: np.ndarray):
        """Row of every region (-1: none) and the features of the regions that hold ``mask`` pixels."""
        rows = np.unique(self.regions[mask])
        x = np.asarray(self.module.region_features(self.ctx, self.regions, rows, self.params), float)
        if x.ndim != 2 or len(x) != len(rows) or not np.isfinite(x).all():
            raise RuleError(f"region_features returned {x.shape}, expected ({len(rows)}, d) finite values")
        row_of = -np.ones(int(self.regions.max()) + 1, np.int64)
        row_of[rows] = np.arange(len(rows))
        return row_of, x


def svm(classifier: Dict[str, Any], d: int) -> SVC:
    """Linear or RBF SVM; gamma "scale" is 1/d for d standardised features, "<k>*scale" is k/d."""
    kernel, C = classifier["kernel"], float(classifier.get("C", 1.0))
    if kernel == "linear":
        return SVC(kernel="linear", C=C, max_iter=LINEAR_SVM_ITERATIONS)
    gamma = classifier.get("gamma", "scale")
    if isinstance(gamma, str):
        gamma = (float(gamma.split("*")[0]) if "*" in gamma else 1.0) / d
    return SVC(kernel="rbf", C=C, gamma=float(gamma), cache_size=500)


def _votes(region_rows: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Pixels per region row and class."""
    k = int(labels.max()) + 1
    return np.bincount(region_rows * k + labels, minlength=(int(region_rows.max()) + 1) * k).reshape(-1, k)


def region_majority(region_rows: np.ndarray, labels: np.ndarray):
    """Rows with training pixels and the majority label of those pixels (ties: smaller class)."""
    votes = _votes(region_rows, labels)
    rows = np.flatnonzero(votes.sum(axis=1))
    return rows, votes[rows].argmax(axis=1)


def fit_predict(x: np.ndarray, rows: np.ndarray, y: np.ndarray, classifier, columns=None) -> np.ndarray:
    """Train on the given regions (features standardised on them) and label every row of ``x``."""
    x = x if columns is None else x[:, columns]
    mu, sd = x[rows].mean(axis=0), x[rows].std(axis=0)
    z = (x - mu) / np.where(sd > 1e-12, sd, 1.0)
    if len(np.unique(y)) == 1:
        return np.full(len(z), y[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return svm(classifier, z.shape[1]).fit(z[rows], y).predict(z)


def fitness(seg: Segmented, gt: np.ndarray, design_mask: np.ndarray, cfg: Dict[str, Any],
            classifier: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """F = (OA_val + OA_grp + 100 mF1_val) / 3 on the design split."""
    classifier = classifier or seg.module.CLASSIFIER
    row_of, x = seg.features(design_mask)
    inner, val = inner_split(gt, design_mask, cfg["inner_seed"], cfg["inner_fraction"])
    rows, y = region_majority(row_of[seg.regions[inner]], gt[inner])
    v = accuracy(gt[val], fit_predict(x, rows, y, classifier)[row_of[seg.regions[val]]])
    # whole regions held out
    rows, y = region_majority(row_of[seg.regions[design_mask]], gt[design_mask])
    order = np.random.default_rng(cfg["group_seed"]).permutation(len(rows))
    n = max(1, int(round(cfg["group_fraction"] * len(rows))))
    held, kept = np.sort(order[:n]), np.sort(order[n:])
    pred = fit_predict(x, rows[kept], y[kept], classifier)
    r = row_of[seg.regions[design_mask]]
    m = np.isin(r, rows[held])
    grp = accuracy(gt[design_mask][m], pred[r[m]])
    size = seg.regions.size / (seg.regions.max() + 1)
    votes = _votes(r, gt[design_mask])
    return {"fitness": (v["oa"] + grp["oa"] + 100 * v["mf1"]) / 3, "oa_val": v["oa"], "oa_grp": grp["oa"],
            "mf1_val": v["mf1"], "regions": int(seg.regions.max()) + 1, "mean_size": float(size),
            "train_purity": 100 * float(votes.max(axis=1).sum() / votes.sum())}


def test(seg: Segmented, gt: np.ndarray, splits, exclude: np.ndarray, classifier=None, columns=None):
    """OA, AA, kappa and mF1 on every split, without the pixels of the design split."""
    classifier = classifier or seg.module.CLASSIFIER
    row_of, x = seg.features(gt > 0)
    out = []
    for s in splits:
        rows, y = region_majority(row_of[seg.regions[s.train]], gt[s.train])
        t = s.test & ~exclude
        out.append(accuracy(gt[t], fit_predict(x, rows, y, classifier, columns)[row_of[seg.regions[t]]]))
    return out


# isolated evaluation of LLM designs ----------------------------------------------------------------

def _child(source, prepared, design_mask, cfg, seed, conn):
    try:
        t0 = time.time()
        seg = Segmented(load_design(source), Context(prepared, seed))
        r = fitness(seg, prepared.gt, design_mask, cfg)
        conn.send({**r, "seconds": time.time() - t0, "error": None})
    except BaseException as e:                       # anything a design does wrong scores zero
        detail = "" if isinstance(e, RuleError) else "\n" + traceback.format_exc()[-800:]
        conn.send({"fitness": 0.0, "error": f"{type(e).__name__}: {e}{detail}"})


def evaluate_isolated(source: str, prepared, design_mask, cfg: Dict[str, Any], seed: int = 0) -> Dict[str, Any]:
    """Fitness of a design on one scene, in its own process with a time limit."""
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    here, there = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child, args=(source, prepared, design_mask, cfg, seed, there))
    p.start()
    there.close()
    try:
        out = here.recv() if here.poll(cfg["stop_seconds"]) else {
            "fitness": 0.0, "error": f"stopped after {cfg['stop_seconds']} s"}
    except EOFError:
        out = {"fitness": 0.0, "error": "the process ended without a result"}
    if p.is_alive():
        p.join(1)
        p.kill()
    p.join()
    return out
