"""Ch. 9: a pool of single classical detectors, the F-score on pairs, and its searches.

A configuration is ``(family, *settings)``, for example ``("canny", 1.0, 25, 150)``. Its settings
depend on the family, so the pool is not a product space and has its own ILS and Taguchi plan.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable, Dict, List, Tuple

import cv2
import numpy as np

from ...doe import l16, sn_larger

Configuration = Tuple[Any, ...]
Families = Dict[str, Dict[str, List[Any]]]
THRESHOLDS = np.arange(1, 100) / 100


def configurations(families: Families) -> List[Configuration]:
    return [(f, *v) for f, settings in families.items() for v in product(*settings.values())]


def _to_8bit(x: np.ndarray) -> np.ndarray:
    top = np.percentile(x, 99.5)
    return np.clip(255 * x / (top if top > 0 else 1.0), 0, 255)


def detect(c: Configuration, image: np.ndarray) -> np.ndarray:
    """Binary edge map (0 or 1) of one configuration on the 8-bit PC1."""
    family, x = c[0], image.astype(np.float64)
    if family == "canny":
        sigma, low, high = c[1:]
        return cv2.Canny(cv2.GaussianBlur(image, (0, 0), sigma), low, high, apertureSize=3, L2gradient=True) / 255.0
    if family == "sobel":
        k, tau = c[1:]
        r = np.hypot(cv2.Sobel(x, cv2.CV_64F, 1, 0, ksize=k), cv2.Sobel(x, cv2.CV_64F, 0, 1, ksize=k))
    elif family == "laplacian":
        k, sigma, tau = c[1:]
        r = np.abs(cv2.Laplacian(cv2.GaussianBlur(x, (0, 0), sigma), cv2.CV_64F, ksize=k))
    elif family == "gabor":
        n, lam, b, tau = c[1:]
        sigma = lam / np.pi * np.sqrt(np.log(2) / 2) * (2 ** b + 1) / (2 ** b - 1)
        r = 0.0
        for i in range(n):
            even, odd = (cv2.filter2D(x, cv2.CV_64F, cv2.getGaborKernel((31, 31), sigma, i * np.pi / n, lam, 0.5, psi))
                         for psi in (0.0, np.pi / 2))
            r = np.maximum(r, np.hypot(even, odd))
    else:
        raise ValueError(f"unknown detector {family!r}")
    return (_to_8bit(r) >= tau).astype(np.float64)


def f_score(p: np.ndarray, y: np.ndarray) -> float:
    """F-score at the best single threshold over all pairs, maximised."""
    positive, best = y.sum(), 0.0
    for t in THRESHOLDS:
        hit = p >= t
        best = max(best, 2 * (hit & (y == 1)).sum() / (hit.sum() + positive))
    return float(best)


# iterated local search ----------------------------------------------------------------------------

@dataclass
class PoolResult:
    configuration: Configuration
    score: float
    scored: List[Configuration]                          # different configurations, in the order scored
    history: List[float] = field(default_factory=list)   # score of the incumbent after every iteration


def random_configuration(families: Families, rng: np.random.Generator, family: str | None = None) -> Configuration:
    f = family or str(rng.choice(list(families)))
    return (f, *(v[int(rng.integers(len(v)))] for v in families[f].values()))


def neighbours(families: Families, c: Configuration) -> List[Configuration]:
    """One setting moved one option up or down. The detector doesn't change."""
    out = []
    for k, options in enumerate(families[c[0]].values(), start=1):
        i = options.index(c[k])
        out += [(*c[:k], options[j], *c[k + 1:]) for j in (i - 1, i + 1) if 0 <= j < len(options)]
    return out


def perturb(families: Families, c: Configuration, rng: np.random.Generator, p_parameter: float = 0.7) -> Configuration:
    """Parameter level: two settings take another option. Family level: another detector with
    random settings."""
    if rng.random() >= p_parameter:
        return random_configuration(families, rng, str(rng.choice([f for f in families if f != c[0]])))
    options, out = list(families[c[0]].values()), list(c)
    for k in rng.choice(len(options), 2, replace=False):
        others = [v for v in options[k] if v != c[k + 1]]
        out[k + 1] = others[int(rng.integers(len(others)))]
    return tuple(out)


def ils(families: Families, score: Callable[[Configuration], float], rng: np.random.Generator,
        patience: int = 10, p_parameter: float = 0.7) -> PoolResult:
    """Local search over the neighbours with first improvement, as in Ch. 7. A new local optimum is
    accepted if it is at least as good, and the run stops after ``patience`` iterations without an
    improvement."""
    scored: Dict[Configuration, float] = {}

    def value(c):
        if c not in scored:
            scored[c] = score(c)
        return scored[c]

    def local_search(c):
        while True:
            around = neighbours(families, c)
            for i in rng.permutation(len(around)):
                if value(around[i]) > value(c):
                    c = around[i]
                    break
            else:
                return c

    current = local_search(random_configuration(families, rng))
    history, stall = [value(current)], 0
    while stall < patience:
        c = local_search(perturb(families, current, rng, p_parameter))
        stall = 0 if value(c) > value(current) else stall + 1
        if value(c) >= value(current):
            current = c
        history.append(value(current))
    return PoolResult(current, value(current), list(scored), history)


# Taguchi baseline ---------------------------------------------------------------------------------

def taguchi(families: Families, score: Callable[[Configuration], float]):
    """L16(4^5): the first column is the detector and the others its settings, whose options repeat
    when there are fewer than four. The detector with the highest mean S/N is selected, then the
    option of each of its settings with the highest mean S/N over its four trial runs."""
    names, runs = list(families), []
    for row in l16():
        f = names[row[0]]
        c = (f, *(v[j % len(v)] for v, j in zip(families[f].values(), row[1:])))
        runs.append({"design": c, "F": score(c), "sn": sn_larger([score(c)])})
    family = {f: float(np.mean([r["sn"] for r in runs if r["design"][0] == f])) for f in names}
    f = max(family, key=family.get)
    mine, chosen = [r for r in runs if r["design"][0] == f], []
    for k, options in enumerate(families[f].values(), start=1):
        means = {o: np.mean([r["sn"] for r in mine if r["design"][k] == o]) for o in options}
        chosen.append(max(means, key=means.get))
    return (f, *chosen), family, runs
