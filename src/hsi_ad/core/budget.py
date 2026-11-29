"""Equal-budget bookkeeping.

Protocol rule 1: a DoE opponent receives the same number of full-pipeline evaluations as the
automated method it is compared with. Every objective call in this package goes through a
:class:`Budget` so the count is enforced, not just reported.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .search_space import Config


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class Evaluation:
    config: Config
    score: float
    cost: int
    seconds: float
    info: Dict[str, Any] = field(default_factory=dict)


class Budget:
    """Counts evaluations and keeps the best configuration seen.

    ``objective(config) -> score`` (higher is better) or ``-> (score, cost, info)`` when one call
    consumes more than one unit (e.g. a GA configuration that runs pop x gens Otsu evaluations).
    """

    def __init__(self, objective: Callable[[Config], Any], limit: int,
                 cost_fn: Optional[Callable[[Config], int]] = None):
        self.objective = objective
        self.limit = int(limit)
        self.cost_fn = cost_fn
        self.used = 0
        self.history: List[Evaluation] = []
        self.best: Optional[Evaluation] = None
        self._cache: Dict[tuple, Evaluation] = {}

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def exhausted(self) -> bool:
        return self.used >= self.limit

    def __call__(self, config: Config, key: Optional[tuple] = None) -> float:
        if key is not None and key in self._cache:
            return self._cache[key].score
        need = self.cost_fn(config) if self.cost_fn else 1
        if self.exhausted() or self.used + need > self.limit:
            raise BudgetExhausted(f"budget of {self.limit} evaluations used ({self.used} spent)")
        t0 = time.perf_counter()
        out = self.objective(dict(config))
        score, cost, info = (out if isinstance(out, tuple) else (out, need, {}))
        ev = Evaluation(dict(config), float(score), int(cost), time.perf_counter() - t0, dict(info))
        self.used += ev.cost
        self.history.append(ev)
        if key is not None:
            self._cache[key] = ev
        if self.best is None or ev.score > self.best.score:
            self.best = ev
        return ev.score

    def summary(self) -> Dict[str, Any]:
        return {"limit": self.limit, "used": self.used, "n_calls": len(self.history),
                "best_score": None if self.best is None else self.best.score,
                "best_config": None if self.best is None else self.best.config}
