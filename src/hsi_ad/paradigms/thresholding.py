"""Multilevel thresholding (Ch. 7). LLA: an artificial bee colony (ABC) that maximises Kapur's
entropy of the 256-bin histogram of PC1. The HLA (ILS or GA) sets [CS, Limit, MCN, a]."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from numba import njit

L = 256


def cumulative(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Prefix sums of p and p ln p of the grey-level histogram."""
    p = np.bincount(image.ravel(), minlength=L) / image.size
    plogp = p * np.log(np.where(p > 0, p, 1.0))
    return np.concatenate([[0.0], np.cumsum(p)]), np.concatenate([[0.0], np.cumsum(plogp)])


@njit(cache=True)
def _kapur(t, P, S):
    total, a = 0.0, 0
    for j in range(len(t) + 1):
        b = t[j] if j < len(t) else 256
        w = P[b] - P[a]
        if w > 1e-15:                      # an empty class adds nothing
            total += np.log(w) - (S[b] - S[a]) / w
        a = b
    return total


@njit(cache=True)
def _repair(x):
    """Round, clip to [1, 255], sort, and make strictly increasing."""
    k = len(x)
    t = np.empty(k, np.int64)
    for i in range(k):
        t[i] = min(max(int(np.floor(x[i] + 0.5)), 1), 255)
    t.sort()
    for i in range(1, k):
        t[i] = max(t[i], t[i - 1] + 1)
    for i in range(k - 1, -1, -1):
        t[i] = min(t[i], 255 - (k - 1 - i))
        if i < k - 1:
            t[i] = min(t[i], t[i + 1] - 1)
    return t


@njit(cache=True)
def _abc(P, S, k, colony, limit, cycles, a, seed):
    np.random.seed(seed)
    n = colony // 2                        # half employed bees, half onlookers
    x = np.random.uniform(1.0, 255.0, (n, k))
    fit = np.empty(n)
    trials = np.zeros(n, np.int64)
    for i in range(n):
        fit[i] = _kapur(_repair(x[i]), P, S)
    best = int(np.argmax(fit))
    best_x, best_f = x[best].copy(), fit[best]
    for _ in range(cycles):
        for phase in range(2):
            chosen = np.arange(n)
            if phase == 1:                 # onlookers pick a source in proportion to its fitness
                wheel = np.cumsum(fit)
                for i in range(n):
                    chosen[i] = min(np.searchsorted(wheel, np.random.random() * wheel[-1]), n - 1)
            for i in chosen:
                j = np.random.randint(k)
                m = np.random.randint(n - 1)
                m += m >= i
                v = x[i].copy()
                v[j] = min(max(x[i, j] + np.random.uniform(-a, a) * (x[i, j] - x[m, j]), 1.0), 255.0)
                f = _kapur(_repair(v), P, S)
                if f > fit[i]:
                    x[i], fit[i], trials[i] = v, f, 0
                    if f > best_f:
                        best_x, best_f = v.copy(), f
                else:
                    trials[i] += 1
        worst = int(np.argmax(trials))     # at most one scout per cycle
        if trials[worst] > limit:
            x[worst] = np.random.uniform(1.0, 255.0, k)
            fit[worst], trials[worst] = _kapur(_repair(x[worst]), P, S), 0
            if fit[worst] > best_f:
                best_x, best_f = x[worst].copy(), fit[worst]
    return _repair(best_x), best_f


@njit(cache=True)
def _best_of(P, S, k, colony, limit, cycles, a, seeds):
    best, seed = -1.0, 0
    for s in seeds:
        f = _abc(P, S, k, colony, limit, cycles, a, s)[1]
        if f > best:
            best, seed = f, s
    return best, seed


def kapur(thresholds, P, S) -> float:
    return float(_kapur(np.asarray(thresholds, np.int64), P, S))


def abc(P, S, k: int, design: Dict[str, Any], seed: int) -> Tuple[List[int], float]:
    """One ABC run: thresholds and their Kapur entropy."""
    t, f = _abc(P, S, k, int(design["CS"]), int(design["Limit"]), int(design["MCN"]), float(design["a"]), int(seed))
    return [int(i) for i in t], float(f)


def best_of_runs(P, S, k: int, design: Dict[str, Any], seeds) -> Tuple[float, int]:
    """Best Kapur entropy over one ABC run per seed, and the seed of that run (design score)."""
    f, s = _best_of(P, S, k, int(design["CS"]), int(design["Limit"]), int(design["MCN"]), float(design["a"]),
                    np.asarray(seeds, np.int64))
    return float(f), int(s)


def apply_thresholds(image: np.ndarray, thresholds) -> np.ndarray:
    """Grey-level class of every pixel: class j holds levels t_j to t_(j+1) - 1."""
    return np.digitize(image, thresholds)


def exact_optimum(P, S, k: int) -> Tuple[List[int], float]:
    """Exact maximum by dynamic programming. Used only to check the code."""
    a, b = np.meshgrid(np.arange(L + 1), np.arange(L + 1), indexing="ij")
    w = P[b] - P[a]
    ok = w > 1e-15
    s = np.where(ok, np.log(np.where(ok, w, 1.0)) - (S[b] - S[a]) / np.where(ok, w, 1.0), 0.0)
    s[b <= a] = -np.inf
    value, back = s[0].copy(), []
    for _ in range(k):
        total = value[:, None] + s
        back.append(total.argmax(axis=0))
        value = total.max(axis=0)
    t, end = [], L
    for bp in reversed(back):
        end = int(bp[end])
        t.append(end)
    return t[::-1], float(value[L])
