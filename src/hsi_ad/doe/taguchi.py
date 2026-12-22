"""Taguchi orthogonal arrays and main effects on the signal-to-noise ratio."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence

import numpy as np

_GF4 = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]])


def l16() -> np.ndarray:
    """L16(4^5) over GF(4): columns a, b, a+b, a+2b, a+3b (addition is the bitwise XOR)."""
    return np.array([[a, b, a ^ b, a ^ _GF4[2, b], a ^ _GF4[3, b]] for a in range(4) for b in range(4)])


def l25() -> np.ndarray:
    """L25(5^6) over GF(5): columns a, b, a+b, a+2b, a+3b, a+4b."""
    return np.array([[a, b] + [(a + k * b) % 5 for k in range(1, 5)] for a in range(5) for b in range(5)])


def sn_larger(y: Sequence[float]) -> float:
    return float(-10 * np.log10(np.mean(1.0 / np.maximum(np.asarray(y, float), 1e-12) ** 2)))


def sn_smaller(y: Sequence[float]) -> float:
    return float(-10 * np.log10(np.mean(np.asarray(y, float) ** 2)))


@dataclass
class TaguchiResult:
    design: Dict[str, Any]               # best level of every factor
    effects: Dict[str, float]            # range of the mean S/N ratios of every factor (dB)
    runs: List[Dict[str, Any]]           # the trial runs: levels, responses, S/N


def taguchi(factors: Dict[str, Sequence[Any]], respond: Callable[[Dict[str, Any]], Sequence[float]],
            sn: Callable[[Sequence[float]], float], array: np.ndarray) -> TaguchiResult:
    names = list(factors)
    columns = array[:, : len(names)]
    runs = []
    for row in columns:
        setting = {n: factors[n][j] for n, j in zip(names, row)}
        y = list(respond(setting))
        runs.append({"design": setting, "y": y, "sn": sn(y)})
    ratios = np.array([r["sn"] for r in runs])
    design, effects = {}, {}
    for c, n in enumerate(names):
        means = np.array([ratios[columns[:, c] == j].mean() for j in range(len(factors[n]))])
        design[n] = factors[n][int(means.argmax())]
        effects[n] = float(means.max() - means.min())
    return TaguchiResult(design, effects, runs)
