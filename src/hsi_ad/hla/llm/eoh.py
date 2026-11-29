"""LLM-driven automated design of region growing, EoH-style (thesis Ch. 8, protocol in Ch. 5).

The search evolves *code*, not parameters: each design is a Python module that defines

    grow_regions(v, params) -> int region map (H, W), regions numbered 1..R
    describe_regions(cube, v, regions, params) -> (R+1, d) feature matrix, row r = region r

Generation 0 is the baseline MRG (the source of the two baseline functions). Each later
generation produces ``offspring`` designs with the operator cycle E1, E2, M1, M2:

* E1 – a design that differs as much as possible from the selected parents
* E2 – the idea the selected parents share, expressed as a new design
* M1 – a structural modification of one parent
* M2 – the same structure as one parent with different parameter choices

Parents are drawn rank-proportionally without replacement; the best ``population`` designs
survive. The search stops after ``budget`` designs (25 = 1 seed + 24 generated in the thesis).
Each design is evaluated in a separate process with a hard time-out.

Selection of the proposed design is done after the search on the logged designs: the best design
that keeps all four parts of the growth rule (``keeps_growth_rule``) is the proposed LLM-MRG.
"""
from __future__ import annotations

import inspect
import json
import multiprocessing as mp
import re
import textwrap
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from ...paradigms import region_growing as rg
from .clients import LLMClient

TASK = textwrap.dedent("""\
    You are designing a region-growing segmentation method for hyperspectral images.
    Write a Python module that defines exactly these two functions (numpy, scipy, scikit-image and
    scikit-learn are available):

        grow_regions(v, params) -> np.ndarray[int]   # v: (H, W) V channel in [0,1]; regions 1..R
        describe_regions(cube, v, regions, params) -> np.ndarray  # (R+1, d) features, row r = region r

    `params` holds intensity_threshold, orientation_threshold (degrees), grid, feature_set, kernel, C.
    Regions are labelled afterwards by an SVM on your features. Fitness is accuracy on held-out
    regions, averaged over five benchmark scenes, with a {time_limit}s time limit per scene.
    To stay a region-growing method, keep: seeds in order of histogram frequency, a distance
    threshold between candidate and seed, an orientation constraint, and growth within grid cells.
    Reply with a one-paragraph idea in curly braces {{...}} followed by one ```python``` block.
    """)

OPERATORS = {
    "E1": "Here are {k} existing designs with their fitness. Propose a new design that is as different "
          "from all of them as possible.",
    "E2": "Here are {k} existing designs with their fitness. Identify the idea they share and propose a new "
          "design built on that idea.",
    "M1": "Here is one design with its fitness. Modify its structure to improve fitness.",
    "M2": "Here is one design with its fitness. Keep its structure and change its parameter choices to "
          "improve fitness.",
}


@dataclass
class Design:
    id: int
    generation: int
    operator: str
    thought: str
    code: str
    parents: List[int] = field(default_factory=list)
    fitness: float = float("-inf")
    per_scene: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None
    keeps_growth_rule: Optional[bool] = None      # filled in after the search, by inspection


def seed_design() -> Design:
    code = "import numpy as np\nfrom collections import deque\nfrom scipy import ndimage as ndi\n" \
           "from hsi_ad.utils import pca_image\nfrom hsi_ad.paradigms.region_growing import _glcm_pairs\n\n" \
           + inspect.getsource(rg.grow_regions) + "\n\n" + inspect.getsource(rg.describe_regions)
    return Design(0, 0, "seed", "Baseline MRG growth rule and GLCM/mean/std region features.", code,
                  keeps_growth_rule=True)


def parse_reply(text: str):
    thought = re.search(r"\{(.*?)\}", text, re.S)
    code = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return (thought.group(1).strip() if thought else ""), (code.group(1) if code else "")


def _worker(code: str, scenes, params, objective, q):
    try:
        ns: Dict = {}
        exec(compile(code, "<design>", "exec"), ns)
        q.put(("ok", objective(ns["grow_regions"], ns["describe_regions"], scenes, params)))
    except Exception:
        q.put(("err", traceback.format_exc(limit=5)))


def evaluate_design(d: Design, scenes, params, objective: Callable, timeout_s: float) -> Design:
    ctx = mp.get_context("fork" if hasattr(mp, "get_context") and "fork" in mp.get_all_start_methods() else "spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(d.code, scenes, params, objective, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        d.error = f"timed out after {timeout_s}s"
        return d
    status, val = q.get() if not q.empty() else ("err", "worker exited without a result")
    if status == "ok":
        d.fitness, d.per_scene = float(np.mean(list(val.values()))), val
    else:
        d.error = val
    return d


class EoHSearch:
    def __init__(self, client: LLMClient, scenes, params: Dict, objective: Callable, population: int = 4,
                 offspring: int = 4, budget: int = 25, operators=("E1", "E2", "M1", "M2"),
                 time_limit_s: float = 300, hard_timeout_s: float = 600, seed: int = 0,
                 log_dir: str | Path = "results/llm_logs"):
        self.client, self.scenes, self.params, self.objective = client, scenes, params, objective
        self.mu, self.lam, self.budget, self.ops = population, offspring, budget, list(operators)
        self.time_limit, self.timeout = time_limit_s, hard_timeout_s * max(1, len(scenes))
        self.rng = np.random.default_rng(seed)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.archive: List[Design] = []

    def _log(self, d: Design):
        self.archive.append(d)
        with open(self.log_dir / "designs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(d)) + "\n")

    def _select(self, pop: List[Design], k: int) -> List[Design]:
        ranked = sorted(pop, key=lambda d: d.fitness, reverse=True)
        w = np.arange(len(ranked), 0, -1, dtype=float)
        idx = self.rng.choice(len(ranked), size=min(k, len(ranked)), replace=False, p=w / w.sum())
        return [ranked[i] for i in idx]

    def _prompt(self, op: str, parents: List[Design]) -> str:
        shown = "\n\n".join(f"Design {p.id} (fitness {p.fitness:.4f}):\n{{{p.thought}}}\n```python\n{p.code}\n```"
                            for p in parents)
        return TASK.format(time_limit=int(self.time_limit)) + "\n" + OPERATORS[op].format(k=len(parents)) \
            + "\n\n" + shown

    def run(self, generations: int = 8, min_improvement: Optional[float] = None) -> List[Design]:
        seed = evaluate_design(seed_design(), self.scenes, self.params, self.objective, self.timeout)
        self._log(seed)
        pop, best_prev, n = [seed], seed.fitness, 1
        for g in range(1, generations + 1):
            children = []
            for j in range(self.lam):
                if n >= self.budget:
                    break
                op = self.ops[j % len(self.ops)]
                parents = self._select(pop, 2 if op in ("E1", "E2") else 1)
                thought, code = parse_reply(self.client.complete(self._prompt(op, parents)))
                d = Design(n, g, op, thought, code, [p.id for p in parents])
                d = evaluate_design(d, self.scenes, self.params, self.objective, self.timeout) if code else d
                if not code:
                    d.error = "no python block in reply"
                self._log(d)
                children.append(d)
                n += 1
            pop = sorted(pop + [c for c in children if c.error is None], key=lambda d: d.fitness, reverse=True)[: self.mu]
            best = pop[0].fitness
            if n >= self.budget or (min_improvement is not None and g > 1 and best - best_prev <= min_improvement):
                break
            best_prev = max(best_prev, best)
        return self.archive


def region_grouped_fitness(grow, describe, scenes, params, holdout: float = 0.25, seed: int = 7) -> Dict[str, float]:
    """Per-scene OA on whole regions held out from the inner-training pixels.

    ``scenes``: list of (name, cube, gt, inner_train_mask). For each scene, 25% of the regions that
    contain inner-training pixels are held out as groups; the SVM is trained on the rest and scored
    on the held-out pixels, so a region never contributes to both sides. The test split is unused.
    Check the exact form against Eq. (llm_fitness) of the thesis before reporting results.
    """
    from ...core.fitness import segmentation_metrics
    out = {}
    for name, cube, gt, inner in scenes:
        pipe = rg.RegionGrowingPipeline({"search_space": {}, "baseline": {}}, grow, describe)
        regions = pipe.segment(cube, params)
        ids = np.unique(regions[inner])
        rng = np.random.default_rng(seed)
        held = rng.choice(ids, size=max(1, int(round(holdout * len(ids)))), replace=False)
        val = inner & np.isin(regions, held)
        tr = inner & ~val
        cls = pipe.label(regions, cube, gt, tr, params, seed)
        out[name] = segmentation_metrics(gt[val], cls[val], int(gt.max()))["oa"]
    return out


def propose(archive: List[Design]) -> Optional[Design]:
    """Best design that keeps the growth rule (keeps_growth_rule must be set by inspection first)."""
    ok = [d for d in archive if d.error is None and d.keeps_growth_rule]
    return max(ok, key=lambda d: d.fitness) if ok else None
