"""ILS, GA and PSO over a discrete design space (Ch. 7 to 9).

A design is a tuple of option indices, one per gene. ``score(design, rng)`` returns the objective,
always minimised here (thresholding passes the negative Kapur entropy). ``cost(design)`` breaks
ties: of two designs with the same score, the cheaper one is better. Each run keeps its own cache,
so a design is scored once per run. Every run stops after ``patience`` iterations or generations
without an improvement of its best design.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Design = Tuple[int, ...]


@dataclass
class Gene:
    name: str
    options: List[Any]
    jump: Tuple[int, int] = (2, 4)      # size of an ILS perturbation, in options
    gaussian: Optional[float] = None    # SD of the GA mutation in options; None: another option at random


class DesignSpace:
    def __init__(self, genes: Sequence[Gene]):
        self.genes = list(genes)
        self.sizes = np.array([len(g.options) for g in self.genes])

    @classmethod
    def from_config(cls, spec: Dict[str, Any]) -> "DesignSpace":
        genes = []
        for name, s in spec.items():
            s = s if isinstance(s, dict) else {"options": s}
            genes.append(Gene(name, list(s["options"]), tuple(s.get("jump", (2, 4))), s.get("gaussian")))
        return cls(genes)

    def __len__(self) -> int:
        return len(self.genes)

    def size(self) -> int:
        return int(np.prod(self.sizes))

    def decode(self, d: Design) -> Dict[str, Any]:
        return {g.name: g.options[i] for g, i in zip(self.genes, d)}

    def encode(self, values: Dict[str, Any]) -> Design:
        return tuple(g.options.index(values[g.name]) for g in self.genes)

    def random(self, rng: np.random.Generator) -> Design:
        return tuple(int(rng.integers(n)) for n in self.sizes)


@dataclass
class SearchResult:
    design: Design
    score: float
    scored: int                      # designs scored (cached repeats are free)
    iterations: int
    history: List[Tuple[int, float]] = field(default_factory=list)  # (designs scored, best score so far)
    seed: Optional[int] = None


class _Run:
    """Cache, tie-break and best-so-far of one run."""

    def __init__(self, score, cost, rng):
        self._score, self._cost, self.rng = score, cost or (lambda d: 0), rng
        self.cache: Dict[Design, Tuple[float, float]] = {}
        self.history: List[Tuple[int, float]] = []

    def __call__(self, d: Design) -> Tuple[float, float]:
        if d not in self.cache:
            self.cache[d] = (float(self._score(d, self.rng)), float(self._cost(d)))
            s = self.cache[d][0]
            if not self.history or s < self.history[-1][1]:
                self.history.append((len(self.cache), s))
        return self.cache[d]

    def result(self, d: Design, iterations: int) -> SearchResult:
        return SearchResult(d, self.cache[d][0], len(self.cache), iterations, self.history)


# iterated local search ----------------------------------------------------------------------------

def jump_perturbation(space: DesignSpace, d: Design, rng: np.random.Generator, n_genes: int = 2) -> Design:
    """``n_genes`` random genes each jump up or down by an amount drawn from their ``jump`` range, and stop at
    the first or last option (Ch. 7)."""
    out = list(d)
    for k in rng.choice(len(space), n_genes, replace=False):
        lo, hi = space.genes[k].jump
        jump = int(rng.integers(lo, hi + 1)) * (1 if rng.random() < 0.5 else -1)
        out[k] = int(np.clip(d[k] + jump, 0, space.sizes[k] - 1))
    return tuple(out)


def selection_perturbation(space: DesignSpace, d: Design, rng: np.random.Generator) -> Design:
    """Add, remove or swap one component, with equal probability among the moves that apply
    (Ch. 9). Option 0 of every gene means that the component is absent."""
    absent = [k for k, v in enumerate(d) if v == 0]
    present = [k for k, v in enumerate(d) if v > 0]
    moves = (["add"] if absent else []) + (["remove", "swap"] if present else [])

    def one(items):
        return items[int(rng.integers(len(items)))]

    move = one(moves)
    out = list(d)
    if move == "add":
        k = one(absent)
        out[k] = int(rng.integers(1, space.sizes[k]))
    elif move == "remove":
        out[one(present)] = 0
    else:
        k = one(present)
        others = [v for v in range(1, space.sizes[k]) if v != d[k]]
        out[k] = one(others) if others else d[k]
    return tuple(out)


def _local_search(space: DesignSpace, run: _Run, d: Design) -> Design:
    """First improvement: genes in random order, one step up or down in random order, until a full
    pass makes no move."""
    moved = True
    while moved:
        moved = False
        for k in run.rng.permutation(len(space)):
            now = run(d)
            for step in ((-1, 1) if run.rng.random() < 0.5 else (1, -1)):
                v = d[k] + int(step)
                if not 0 <= v < space.sizes[k]:
                    continue
                n = d[:k] + (v,) + d[k + 1:]
                if run(n) < now:
                    d, moved = n, True
                    break
    return d


def ils(space: DesignSpace, score: Callable, rng: np.random.Generator, cost: Optional[Callable] = None,
        perturb: Callable = jump_perturbation, patience: int = 10, **_) -> SearchResult:
    run = _Run(score, cost, rng)
    current = best = _local_search(space, run, space.random(rng))
    stall = iterations = 0
    while stall < patience:
        iterations += 1
        candidate = _local_search(space, run, perturb(space, current, rng))
        if run(candidate)[0] <= run(current)[0]:       # accepted if at least as good
            current = candidate
        if run(current) < run(best):
            best, stall = current, 0
        else:
            stall += 1
    return run.result(best, iterations)


# genetic algorithm --------------------------------------------------------------------------------

def _mutate(space: DesignSpace, d: Sequence[int], rng: np.random.Generator, rate: float) -> Design:
    out = list(d)
    for k, g in enumerate(space.genes):
        if rng.random() >= rate:
            continue
        n = len(g.options)
        if g.gaussian is not None:
            out[k] = int(np.clip(np.round(out[k] + rng.normal(0, g.gaussian)), 0, n - 1))
        elif n > 1:
            out[k] = int(rng.choice([v for v in range(n) if v != out[k]]))      # a different option, uniformly
    return tuple(out)


def ga(space: DesignSpace, score: Callable, rng: np.random.Generator, cost: Optional[Callable] = None,
       population: int = 50, tournament: int = 3, crossover: float = 0.9, mutation: float = 0.25,
       patience: int = 10, **_) -> SearchResult:
    """Generational GA with one elite, tournament selection and uniform crossover."""
    run = _Run(score, cost, rng)
    pop = [space.random(rng) for _ in range(population)]
    best = min(pop, key=run)
    stall = generations = 0

    def parent() -> Design:
        return min((pop[i] for i in rng.choice(population, tournament, replace=False)), key=run)

    while stall < patience:
        generations += 1
        new = [min(pop, key=run)]
        while len(new) < population:
            a, b = parent(), parent()
            if rng.random() < crossover:
                coin = rng.random(len(space)) < 0.5
                a, b = (tuple(x if c else y for c, x, y in zip(coin, a, b)),
                        tuple(y if c else x for c, x, y in zip(coin, a, b)))
            new += [_mutate(space, a, rng, mutation), _mutate(space, b, rng, mutation)]
        pop = new[:population]
        leader = min(pop, key=run)
        if run(leader) < run(best):
            best, stall = leader, 0
        else:
            stall += 1
    return run.result(best, generations)


# particle swarm optimisation ----------------------------------------------------------------------

def pso(space: DesignSpace, score: Callable, rng: np.random.Generator, particles: int = 50, w: float = 0.7298,
        c1: float = 1.49618, c2: float = 1.49618, initial_velocity: float = 0.10, velocity_clamp: float = 0.50,
        patience: int = 10, **_) -> SearchResult:
    """Global-best PSO. A position is rounded to the nearest option of every gene."""
    run = _Run(score, None, rng)
    span = (space.sizes - 1).astype(float)
    x = rng.random((particles, len(space))) * span
    v = rng.uniform(-initial_velocity, initial_velocity, x.shape) * span

    def design(p: np.ndarray) -> Design:
        return tuple(int(i) for i in np.rint(p))

    f = np.array([run(design(p))[0] for p in x])
    pbest, pf = x.copy(), f.copy()
    g = int(pf.argmin())
    gbest, gf = pbest[g].copy(), pf[g]
    stall = iterations = 0
    while stall < patience:
        iterations += 1
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        v = np.clip(w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x), -velocity_clamp * span, velocity_clamp * span)
        x = x + v
        outside = (x < 0) | (x > span)
        x, v = np.clip(x, 0, span), np.where(outside, 0.0, v)
        f = np.array([run(design(p))[0] for p in x])
        better = f < pf
        pbest[better], pf[better] = x[better], f[better]
        g = int(pf.argmin())
        if pf[g] < gf:
            gbest, gf, stall = pbest[g].copy(), pf[g], 0
        else:
            stall += 1
    return run.result(design(gbest), iterations)
