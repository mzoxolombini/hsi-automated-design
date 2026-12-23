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
        if w > 0:                          # an empty class adds nothing
            total += -(S[b] - S[a]) / w + np.log(w)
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
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + 1
    for i in range(k - 1, -1, -1):
        t[i] = min(t[i], 255 - (k - 1 - i))
        if i > 0 and t[i - 1] >= t[i]:
            t[i - 1] = t[i] - 1
    return t


# The random generator of the thesis experiments: xoshiro256** seeded by splitmix64.

@njit(cache=True)
def _rotl(x, k):
    return (x << np.uint64(k)) | (x >> np.uint64(64 - k))


@njit(cache=True)
def _seeded(seed):
    s, z = np.empty(4, np.uint64), np.uint64(seed)
    for i in range(4):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        y = z
        y = (y ^ (y >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        y = (y ^ (y >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        s[i] = y ^ (y >> np.uint64(31))
    return s


@njit(cache=True)
def _uniform(s):
    r = _rotl(s[1] * np.uint64(5), 7) * np.uint64(9)
    t = s[1] << np.uint64(17)
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = _rotl(s[3], 45)
    return float(r >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _abc(P, S, k, colony, limit, cycles, a, seed):
    g = _seeded(seed)
    n = colony // 2                        # half employed bees, half onlookers
    x, fit, trials = np.empty((n, k)), np.empty(n), np.zeros(n, np.int64)
    best_t, best_f = np.empty(k, np.int64), -1.0
    for i in range(n):
        for j in range(k):
            x[i, j] = _uniform(g) * 255.0
        t = _repair(x[i])
        fit[i] = _kapur(t, P, S)
        if fit[i] > best_f:
            best_t, best_f = t, fit[i]
    for _ in range(cycles):
        for phase in range(2):
            total = 0.0
            if phase == 1:
                for i in range(n):
                    total += fit[i]
            for q in range(n):
                i = q
                if phase == 1:             # onlookers pick a source in proportion to its fitness
                    u, acc, i = _uniform(g) * total, 0.0, n - 1
                    for c in range(n):
                        acc += fit[c]
                        if u <= acc:
                            i = c
                            break
                j = int(_uniform(g) * k)
                m = int(_uniform(g) * (n - 1))
                if m >= i:
                    m += 1
                v = x[i].copy()
                phi = (2 * _uniform(g) - 1) * a
                v[j] = min(max(x[i, j] + phi * (x[i, j] - x[m, j]), 0.0), 255.0)
                t = _repair(v)
                f = _kapur(t, P, S)
                if f > fit[i]:
                    x[i], fit[i], trials[i] = v, f, 0
                    if f > best_f:
                        best_t, best_f = t, f
                else:
                    trials[i] += 1
        worst = int(np.argmax(trials))     # at most one scout per cycle
        if trials[worst] > limit:
            for j in range(k):
                x[worst, j] = _uniform(g) * 255.0
            t = _repair(x[worst])
            fit[worst], trials[worst] = _kapur(t, P, S), 0
            if fit[worst] > best_f:
                best_t, best_f = t, fit[worst]
    return best_t, best_f


@njit(cache=True)
def _best_of(P, S, k, colony, limit, cycles, a, seeds):
    best, seed = -1.0, np.uint64(0)
    for s in seeds:
        f = _abc(P, S, k, colony, limit, cycles, a, s)[1]
        if f > best:
            best, seed = f, s
    return best, seed


def kapur(thresholds, P, S) -> float:
    return float(_kapur(np.asarray(thresholds, np.int64), P, S))


def abc(P, S, k: int, design: Dict[str, Any], seed: int) -> Tuple[List[int], float]:
    """One ABC run: thresholds and their Kapur entropy."""
    t, f = _abc(P, S, k, int(design["CS"]), int(design["Limit"]), int(design["MCN"]), float(design["a"]), np.uint64(seed))
    return [int(i) for i in t], float(f)


def best_of_runs(P, S, k: int, design: Dict[str, Any], seeds) -> Tuple[float, int]:
    """Best Kapur entropy over one ABC run per seed, and the seed of that run (design score)."""
    f, s = _best_of(P, S, k, int(design["CS"]), int(design["Limit"]), int(design["MCN"]), float(design["a"]),
                    np.asarray(seeds, np.uint64))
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
