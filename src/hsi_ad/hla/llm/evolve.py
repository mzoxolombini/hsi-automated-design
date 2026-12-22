"""LLM-driven (mu + lambda) evolutionary search over region-growing code (Ch. 10, Algorithm LLM-MRG).

The LLM is the only variation operator. Every prompt goes to a new session that sees nothing else,
and every prompt, reply, design and score is kept under ``log_dir``. A search that is started again
reuses the stored replies, so it continues where it stopped.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np

from ...utils import NpEncoder
from . import prompts

PARENTS = {"E1": 0, "E2": 2, "M1": 1, "M2": 1}


def select_parents(population: List[Dict[str, Any]], n: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """Without replacement, with a probability proportional to the rank (the best has the most)."""
    ranked = sorted(population, key=lambda d: -d["fitness"])
    w = np.arange(len(ranked), 0, -1, dtype=float)
    return [ranked[i] for i in rng.choice(len(ranked), n, replace=False, p=w / w.sum())]


def search(client, seed_code: str, evaluate: Callable[[str], Dict[str, Dict[str, Any]]], scenes: Dict[str, tuple],
           log_dir, population: int = 4, offspring: int = 4, generations: int = 6,
           first_cycle: Sequence[str] = ("E1", "E1", "M1", "M2"), cycle: Sequence[str] = ("E1", "E2", "M1", "M2"),
           stated_seconds: float = 300, stop_seconds: float = 600, seed: int = 0) -> List[Dict[str, Any]]:
    """Returns every design evaluated; the result of the search is the one with the highest fitness.
    ``evaluate(code)`` gives {scene: {"fitness": ..., "error": ...}}; F is the mean over the scenes."""
    rng, log = np.random.default_rng(seed), Path(log_dir)
    (log / "designs").mkdir(parents=True, exist_ok=True)
    archive: List[Dict[str, Any]] = []

    def add(code: str, generation: int, operator: str, parents: List[int]) -> Dict[str, Any]:
        i = len(archive)
        stored = log / "designs" / f"design_{i:02d}.json"
        if stored.exists() and json.loads(stored.read_text(encoding="utf-8"))["code"] == code:
            design = json.loads(stored.read_text(encoding="utf-8"))
        else:
            result = evaluate(code)
            design = {"id": i, "generation": generation, "operator": operator, "parents": parents, "code": code,
                      "fitness": float(np.mean([r["fitness"] for r in result.values()])), "scenes": result}
            stored.write_text(json.dumps(design, cls=NpEncoder, indent=1), encoding="utf-8")
            (log / "designs" / f"design_{i:02d}.py").write_text(code, encoding="utf-8")
        archive.append(design)
        print(f"generation {generation} {operator:<4} design {i:02d}  F = {design['fitness']:.2f}", flush=True)
        return design

    pop = [add(seed_code, 0, "seed", [])]
    for g in range(1, generations + 1):
        ops, children = (first_cycle if g == 1 else cycle), []
        for j in range(offspring):
            op = ops[j % len(ops)]
            shown = pop if op == "E1" else select_parents(pop, PARENTS[op], rng)
            prompt = prompts.build(op, shown, scenes, stated_seconds, stop_seconds)
            code = prompts.extract_code(client.complete(prompt))
            children.append(add(code, g, op, [d["id"] for d in shown]))
        pop = sorted(pop + children, key=lambda d: -d["fitness"])[:population]
    return archive
