"""Low-level algorithm (LLA) tuning: the Grid Search / Design-of-Experiments opponents (scope item 2).

Four plans, all scored with the same validation fitness and capped at the same budget as the
automated method they face:

* OFAT    – vary one factor at a time from the defaults, keep the best level; sum(L_f - 1) + 1 runs
* grid    – full factorial over coarse levels, shrunk until it fits the budget
* taguchi – L25(5^6) orthogonal array, larger-the-better S/N main effects, plus a confirmation run
* smac    – SMAC3 random-forest surrogate with expected improvement (optional dependency)

Each returns the :class:`Budget`, whose ``best`` is the configuration carried to the test split
and whose ``used`` is the number of evaluations actually spent (reported, per protocol rule 1).
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..core.budget import Budget, BudgetExhausted
from ..core.search_space import Config, SearchSpace


def ofat(budget: Budget, space: SearchSpace, rng=None, start: Optional[Config] = None) -> Budget:
    current = dict(start or space.default())
    try:
        best = budget(current, space.key(current))
        for f in space.factors:
            for level in f.levels:
                if level == current[f.name]:
                    continue
                cand = {**current, f.name: level}
                s = budget(cand, space.key(cand))
                if s > best:
                    best, current = s, cand
    except BudgetExhausted:
        pass
    return budget


def grid_levels_for_budget(space: SearchSpace, limit: int, levels: Optional[Dict[str, Sequence[Any]]] = None
                           ) -> Dict[str, List[Any]]:
    """Explicit levels (from the strand config) if given; otherwise shrink every factor evenly."""
    if levels:
        return {k: list(v) for k, v in levels.items()}
    n = {f.name: len(f.levels) for f in space.factors}
    while int(np.prod(list(n.values()))) > limit and max(n.values()) > 1:
        k = max(n, key=n.get)
        n[k] -= 1
    out = {}
    for f in space.factors:
        idx = np.unique(np.round(np.linspace(0, len(f.levels) - 1, n[f.name])).astype(int))
        out[f.name] = [f.levels[i] for i in idx]
    return out


def grid_search(budget: Budget, space: SearchSpace, rng=None, levels: Optional[Dict[str, Sequence[Any]]] = None) -> Budget:
    lv = grid_levels_for_budget(space, budget.limit, levels)
    base = space.default()
    names = list(lv)
    try:
        for combo in itertools.product(*(lv[n] for n in names)):
            cand = {**base, **dict(zip(names, combo))}
            budget(cand, space.key(cand))
    except BudgetExhausted:
        pass
    return budget


def l25() -> np.ndarray:
    """L25(5^6) strength-2 orthogonal array over GF(5): columns a, b, a+b, a+2b, a+3b, a+4b (mod 5)."""
    rows = []
    for a in range(5):
        for b in range(5):
            rows.append([a, b] + [(a + k * b) % 5 for k in range(1, 5)])
    return np.array(rows, dtype=int)


def sn_larger_is_better(y: Sequence[float]) -> float:
    y = np.maximum(np.asarray(y, float), 1e-12)
    return float(-10 * np.log10(np.mean(1.0 / y ** 2)))


def taguchi(budget: Budget, space: SearchSpace, rng=None, repeats: int = 1,
            confirm_outside_budget: bool = True) -> Budget:
    """Up to six five-level factors in the 25 runs of L25(5^6), then a confirmation run.

    The array is always run whole so it stays orthogonal. The main-effect optimum is usually not
    one of the 25 rows; its confirmation run is one extra evaluation. With
    ``confirm_outside_budget`` it is allowed past the limit and shows up in ``budget.used`` so it
    can be reported; otherwise it is skipped when the budget is already spent. The better of the
    confirmation run and the best array run is kept (``budget.best``)."""
    factors = [f for f in space.factors if len(f.levels) == 5][:6]
    if not factors:
        raise ValueError("Taguchi L25 needs factors with exactly five levels")
    arr = l25()[:, : len(factors)]
    base = space.default()
    sn = np.full(len(arr), np.nan)
    try:
        for i, row in enumerate(arr):
            cand = {**base, **{f.name: f.levels[j] for f, j in zip(factors, row)}}
            ys = [budget(cand, None if r else space.key(cand)) for r in range(repeats)]
            sn[i] = sn_larger_is_better(ys)
    except BudgetExhausted:
        pass
    done = ~np.isnan(sn)
    if not done.any():
        return budget
    main = {}
    for c, f in enumerate(factors):
        eff = [np.mean(sn[done & (arr[:, c] == lvl)]) if np.any(done & (arr[:, c] == lvl)) else -np.inf
               for lvl in range(5)]
        main[f.name] = f.levels[int(np.argmax(eff))]
    confirm = {**base, **main}
    if budget.remaining < 1 and confirm_outside_budget:
        budget.limit += 1
    try:
        budget(confirm, space.key(confirm))
    except BudgetExhausted:
        pass
    return budget


def smac(budget: Budget, space: SearchSpace, rng=None, n_initial: int = 5, seed: int = 0) -> Budget:
    try:
        from ConfigSpace import Categorical, ConfigurationSpace, Float, Integer
        from smac import HyperparameterOptimizationFacade, Scenario
    except ImportError as e:  # pragma: no cover
        raise ImportError("SMAC opponent needs `pip install smac` (or hsi-ad[smac])") from e

    cs = ConfigurationSpace(seed=seed)
    for f in space.factors:
        if f.type == "cat":
            cs.add(Categorical(f.name, [str(v) for v in f.levels], default=str(f.default)))
        elif f.type == "int":
            cs.add(Integer(f.name, (int(f.low), int(f.high)), default=int(f.default), log=f.log))
        else:
            cs.add(Float(f.name, (float(f.low), float(f.high)), default=float(f.default), log=f.log))
    cat_map = {f.name: {str(v): v for v in f.levels} for f in space.factors if f.type == "cat"}

    def target(cfg, seed: int = 0) -> float:
        c = {k: cat_map[k][v] if k in cat_map else v for k, v in dict(cfg).items()}
        try:
            return -budget(c)
        except BudgetExhausted:
            return 0.0

    scenario = Scenario(cs, deterministic=True, n_trials=budget.remaining, seed=seed)
    init = HyperparameterOptimizationFacade.get_initial_design(scenario, n_configs=n_initial)
    HyperparameterOptimizationFacade(scenario, target, initial_design=init, overwrite=True).optimize()
    return budget


DOE_METHODS = {"ofat": ofat, "grid": grid_search, "taguchi": taguchi, "smac": smac}
