"""High-level algorithms (HLA): the computational-intelligence searches that configure or construct
the low-level segmentation algorithm (scope item 1).

All of them search a :class:`SearchSpace` through its unit-cube encoding, call the objective only
through a :class:`Budget`, and stop when the budget is spent. Higher fitness is better.

* ``ils``     – iterated local search (trajectory; perturb, local step, accept if better)
* ``sa``      – simulated annealing (single-point configurator)
* ``meta_ga`` – genetic algorithm over configurations (multipoint configurator)
* ``de``      – differential evolution, rand/1/bin (multipoint configurator)
* ``pso``     – global-best particle swarm (used by the watershed PSO benchmark)
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from ..core.budget import Budget, BudgetExhausted
from ..core.search_space import SearchSpace


def _f(budget: Budget, space: SearchSpace, x: np.ndarray) -> float:
    c = space.decode(np.clip(x, 0, 1))
    return budget(c, space.key(c))


def _rng(rng):
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def ils(budget: Budget, space: SearchSpace, rng=None, perturbation_strength: float = 0.2,
        local_step: float = 0.05, local_tries: int = 2, patience: int | None = None, start=None, **_) -> Budget:
    rng = _rng(rng)
    x = space.encode(start) if start else space.encode(space.default())
    try:
        fx = _f(budget, space, x)
        stall = 0
        while not budget.exhausted():
            y = np.clip(x + rng.normal(0, perturbation_strength, len(x)), 0, 1)      # perturbation
            fy = _f(budget, space, y)
            for _ in range(local_tries):                                            # local search
                z = np.clip(y + rng.normal(0, local_step, len(x)), 0, 1)
                fz = _f(budget, space, z)
                if fz > fy:
                    y, fy = z, fz
            if fy > fx:                                                             # acceptance
                x, fx, stall = y, fy, 0
            else:
                stall += 1
                if patience and stall >= patience:
                    break
    except BudgetExhausted:
        pass
    return budget


def sa(budget: Budget, space: SearchSpace, rng=None, t0: float = 1.0, cooling: float = 0.95,
       step: float = 0.15, start=None, **_) -> Budget:
    rng = _rng(rng)
    x = space.encode(start) if start else space.encode(space.default())
    t = t0
    try:
        fx = _f(budget, space, x)
        scale = max(abs(fx), 1e-6)
        while not budget.exhausted():
            y = np.clip(x + rng.normal(0, step, len(x)), 0, 1)
            fy = _f(budget, space, y)
            if fy >= fx or rng.random() < np.exp((fy - fx) / (scale * max(t, 1e-9))):
                x, fx = y, fy
            t *= cooling
    except BudgetExhausted:
        pass
    return budget


def meta_ga(budget: Budget, space: SearchSpace, rng=None, population: int = 10, pc: float = 0.9,
            pm: float = 0.2, tournament: int = 3, elitism: int = 1, **_) -> Budget:
    rng = _rng(rng)
    d = len(space)
    pop = rng.random((population, d))
    pop[0] = space.encode(space.default())
    try:
        fit = np.array([_f(budget, space, x) for x in pop])
        while not budget.exhausted():
            order = np.argsort(-fit)
            children = [pop[i].copy() for i in order[:elitism]]
            while len(children) < population:
                pa, pb = (pop[max(rng.choice(population, tournament, replace=False), key=lambda i: fit[i])]
                          for _ in range(2))
                child = np.where(rng.random(d) < 0.5, pa, pb) if rng.random() < pc else pa.copy()
                m = rng.random(d) < pm
                child[m] = np.clip(child[m] + rng.normal(0, 0.2, m.sum()), 0, 1)
                children.append(child)
            new = np.array(children)
            new_fit = fit[order[:elitism]].tolist() + [_f(budget, space, x) for x in new[elitism:]]
            pop, fit = new, np.array(new_fit)
    except BudgetExhausted:
        pass
    return budget


def de(budget: Budget, space: SearchSpace, rng=None, population: int = 10, F: float = 0.5,
       CR: float = 0.9, **_) -> Budget:
    rng = _rng(rng)
    d = len(space)
    pop = rng.random((population, d))
    pop[0] = space.encode(space.default())
    try:
        fit = np.array([_f(budget, space, x) for x in pop])
        while not budget.exhausted():
            for i in range(population):
                a, b, c = pop[rng.choice([j for j in range(population) if j != i], 3, replace=False)]
                mutant = np.clip(a + F * (b - c), 0, 1)
                cross = rng.random(d) < CR
                cross[rng.integers(d)] = True
                trial = np.where(cross, mutant, pop[i])
                ft = _f(budget, space, trial)
                if ft >= fit[i]:
                    pop[i], fit[i] = trial, ft
    except BudgetExhausted:
        pass
    return budget


def pso(budget: Budget, space: SearchSpace, rng=None, particles: int = 20, w: float = 0.7,
        c1: float = 1.5, c2: float = 1.5, **_) -> Budget:
    rng = _rng(rng)
    d = len(space)
    x = rng.random((particles, d))
    x[0] = space.encode(space.default())
    v = np.zeros_like(x)
    try:
        f = np.array([_f(budget, space, p) for p in x])
        pbest, pf = x.copy(), f.copy()
        g = pbest[pf.argmax()].copy()
        while not budget.exhausted():
            r1, r2 = rng.random((2, particles, d))
            v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (g - x)
            x = np.clip(x + v, 0, 1)
            for i in range(particles):
                fi = _f(budget, space, x[i])
                if fi > pf[i]:
                    pbest[i], pf[i] = x[i].copy(), fi
            g = pbest[pf.argmax()].copy()
    except BudgetExhausted:
        pass
    return budget


HLA_METHODS: Dict[str, Callable[..., Budget]] = {
    "ils": ils, "sa": sa, "meta_ga": meta_ga, "de": de, "pso": pso,
}
