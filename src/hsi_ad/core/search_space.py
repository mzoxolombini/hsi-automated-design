"""Search spaces over algorithm primitives and parameters.

Every strand describes what may be configured as a :class:`SearchSpace`. The same object is used
by the high-level algorithms (ILS, SA, GA, DE, PSO) through a unit-cube encoding and by the
DoE opponents (OFAT, grid, Taguchi, SMAC) through the discrete ``levels`` of each factor, so the
two sides of every comparison search exactly the same space.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

Config = Dict[str, Any]


@dataclass
class Factor:
    name: str
    type: str                      # "int" | "float" | "cat"
    low: Optional[float] = None
    high: Optional[float] = None
    levels: List[Any] = field(default_factory=list)
    log: bool = False
    default: Any = None

    def __post_init__(self):
        if self.type not in {"int", "float", "cat"}:
            raise ValueError(f"{self.name}: unknown factor type {self.type!r}")
        if self.type == "cat" and not self.levels:
            raise ValueError(f"{self.name}: categorical factor needs levels")
        if self.type != "cat" and (self.low is None or self.high is None):
            if not self.levels:
                raise ValueError(f"{self.name}: numeric factor needs low/high or levels")
            self.low, self.high = min(self.levels), max(self.levels)
        if self.default is None:
            self.default = self.levels[len(self.levels) // 2] if self.levels else self.decode(0.5)

    # unit-interval encoding -------------------------------------------------
    def decode(self, u: float) -> Any:
        u = float(np.clip(u, 0.0, 1.0))
        if self.type == "cat":
            return self.levels[min(int(u * len(self.levels)), len(self.levels) - 1)]
        lo, hi = float(self.low), float(self.high)
        if self.log:
            v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        else:
            v = lo + u * (hi - lo)
        return int(round(v)) if self.type == "int" else v

    def encode(self, v: Any) -> float:
        if self.type == "cat":
            return (self.levels.index(v) + 0.5) / len(self.levels)
        lo, hi = float(self.low), float(self.high)
        if hi == lo:
            return 0.5
        if self.log:
            return (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
        return (float(v) - lo) / (hi - lo)


class SearchSpace:
    def __init__(self, factors: Sequence[Factor]):
        self.factors = list(factors)
        self.names = [f.name for f in self.factors]

    @classmethod
    def from_config(cls, spec: Dict[str, Dict[str, Any]], defaults: Optional[Config] = None) -> "SearchSpace":
        defaults = defaults or {}
        factors = []
        for name, s in spec.items():
            factors.append(Factor(name=name, type=s["type"], low=s.get("low"), high=s.get("high"),
                                  levels=list(s.get("levels", [])), log=bool(s.get("log", False)),
                                  default=defaults.get(name)))
        return cls(factors)

    def __len__(self) -> int:
        return len(self.factors)

    def default(self) -> Config:
        return {f.name: f.default for f in self.factors}

    def decode(self, x: np.ndarray) -> Config:
        return {f.name: f.decode(u) for f, u in zip(self.factors, x)}

    def encode(self, config: Config) -> np.ndarray:
        return np.array([f.encode(config[f.name]) for f in self.factors], dtype=float)

    def sample(self, rng: np.random.Generator) -> Config:
        return self.decode(rng.random(len(self)))

    def sample_levels(self, rng: np.random.Generator) -> Config:
        return {f.name: f.levels[rng.integers(len(f.levels))] if f.levels else f.decode(rng.random())
                for f in self.factors}

    def key(self, config: Config) -> tuple:
        return tuple((n, round(v, 10) if isinstance(v, float) else v) for n, v in sorted(config.items()))
