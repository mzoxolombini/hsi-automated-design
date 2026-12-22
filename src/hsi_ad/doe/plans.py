"""The four DoE plans that compete with the LLM search (Ch. 10): 25 evaluations each.

``evaluate(config) -> fitness`` is maximised. Every plan returns the list of its evaluations.
"""
from __future__ import annotations

import itertools
from typing import Any, Callable, Dict, List, Sequence

from .taguchi import l25, sn_larger, taguchi

Config = Dict[str, Any]
Evaluate = Callable[[Config], float]


def ofat(levels: Dict[str, Sequence[Any]], default: Config, evaluate: Evaluate, **_) -> List[Dict[str, Any]]:
    """Factors in turn, best level kept: sum(L - 1) + 1 evaluations."""
    current, best = dict(default), evaluate(default)
    out = [{"config": dict(default), "fitness": best}]
    for name, values in levels.items():
        start = current[name]
        for v in values:
            if v == start:
                continue
            c = {**current, name: v}
            f = evaluate(c)
            out.append({"config": c, "fitness": f})
            if f > best:
                current, best = c, f
    return out


def grid_search(levels, default, evaluate, factors: Sequence[str] = ("T_I", "kernel"), **_):
    """Full factorial over two factors, the others at their baseline level."""
    out = []
    for combo in itertools.product(*(levels[f] for f in factors)):
        c = {**default, **dict(zip(factors, combo))}
        out.append({"config": c, "fitness": evaluate(c)})
    return out


def taguchi_l25(levels, default, evaluate, **_):
    """L25(5^6), larger-the-better S/N, and one confirmation run of the best levels."""
    r = taguchi(levels, lambda c: [evaluate(c)], sn_larger, l25())
    out = [{"config": t["design"], "fitness": t["y"][0]} for t in r.runs]
    seen = [o for o in out if o["config"] == r.design]
    out.append({"config": r.design, "fitness": seen[0]["fitness"] if seen else evaluate(r.design),
                "confirmation": True})
    return out


def smac(levels, default, evaluate, budget: int = 25, initial: int = 5, seed: int = 0, **_):
    """SMAC3: five random configurations, then a random-forest surrogate."""
    try:
        from ConfigSpace import Categorical, ConfigurationSpace
        from smac import HyperparameterOptimizationFacade as Facade, Scenario
        from smac.initial_design.random_design import RandomInitialDesign
    except ImportError as e:                                                    # pragma: no cover
        raise ImportError('SMAC needs `pip install -e ".[smac]"`') from e
    cs = ConfigurationSpace(seed=seed)
    for name, values in levels.items():
        cs.add(Categorical(name, [str(v) for v in values], ordered=not isinstance(values[0], str)))
    back = {n: {str(v): v for v in vs} for n, vs in levels.items()}
    out: List[Dict[str, Any]] = []

    def target(cfg, seed: int = 0) -> float:
        c = {n: back[n][str(cfg[n])] for n in levels}
        out.append({"config": c, "fitness": evaluate(c)})
        return -out[-1]["fitness"]

    scenario = Scenario(cs, deterministic=True, n_trials=budget, seed=seed)
    Facade(scenario, target, initial_design=RandomInitialDesign(scenario, n_configs=initial, max_ratio=1.0),
           overwrite=True).optimize()
    return out


PLANS = {"ofat": ofat, "grid": grid_search, "taguchi": taguchi_l25, "smac": smac}
