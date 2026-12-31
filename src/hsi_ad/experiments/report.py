"""Tables and statistical tests of Ch. 7 to 10, from the stored test results."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from ..evaluation.stats import holm, mann_whitney, paired_wilcoxon
from ..utils import load_json
from .region_growing import THESIS_SMAC

MEASURES = {"thresholding": ["kapur", "oa", "aa", "kappa", "psnr", "mse"], "watershed": ["oa", "aa", "kappa"],
            "edge_detection": ["loss", "oa", "aa", "kappa"], "edge_pool": ["F", "oa", "aa", "kappa"],
            "region_growing": ["oa"]}


def _measures(paradigm: str) -> List[str]:
    return MEASURES[paradigm] + (["aa", "kappa", "mf1"] if paradigm == "region_growing" else [])


def load(out, paradigm: str) -> pd.DataFrame:
    parts = []
    for path in sorted((Path(out) / paradigm).glob("*/test.json")):
        d = pd.DataFrame(load_json(path))
        d.insert(0, "dataset", path.parent.name)
        parts.append(d)
    if not parts:
        raise FileNotFoundError(f"no test results under {Path(out) / paradigm}")
    return pd.concat(parts, ignore_index=True)


def _keys(paradigm: str) -> List[str]:
    return ["dataset"] + {"thresholding": ["K"], "region_growing": ["split"]}.get(paradigm, [])


def means(d: pd.DataFrame, paradigm: str, measure: str) -> pd.DataFrame:
    return d.pivot_table(index=_keys(paradigm), columns="method", values=measure, aggfunc="mean", sort=False)


def _pairs(paradigm: str, methods: List[str], fitness=None):
    if paradigm == "thresholding":
        return list(combinations(["ABC", "ILSABC", "GAABC"], 2))
    if paradigm == "watershed":
        return [("WS", "PSO-WS"), ("WS", "GA-WS")]
    if paradigm == "edge_pool":
        return [("HED", "ILS-HED")]
    if paradigm == "edge_detection":
        return list(combinations(["HED", "TG-HED", "ILS-HED"], 2))
    rivals = ["MRG-ASVM", "Baseline MRG", fitness, "Baseline MRG, SVM of LLM-MRG"]
    return [(r, "LLM-MRG") for r in rivals if r in methods and "LLM-MRG" in methods]


def best_doe(out) -> str | None:
    """The DoE plan with the highest fitness, chosen before testing. The SMAC design of the thesis
    stands in for it when it was tested, because SMAC finds another design in other versions."""
    tested = [r["method"] for p in (Path(out) / "region_growing").glob("*/test.json") for r in load_json(p)]
    if THESIS_SMAC in tested:
        return THESIS_SMAC
    runs = {p.stem[4:]: load_json(p)["best"]["fitness"] for p in (Path(out) / "region_growing").glob("doe_*.json")}
    return f"DoE {max(runs, key=runs.get)}" if runs else None


def tests(d: pd.DataFrame, paradigm: str, out) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank tests over the shared runs. Holm within each dataset, level or
    split, and measure; the watershed tests against WS are not corrected (Ch. 8), and
    edge_pool has a single comparison, so there is nothing to correct (Ch. 9)."""
    rows = []
    zeros = "zsplit" if paradigm in ("edge_detection", "edge_pool") else "wilcox"
    for key, g in d.groupby(_keys(paradigm), sort=False):
        for measure in _measures(paradigm):
            table = g.pivot(index="run", columns="method", values=measure)
            pairs = [p for p in _pairs(paradigm, list(table), best_doe(out)) if set(p) <= set(table)]
            if not pairs:
                continue
            p = [paired_wilcoxon(table[b], table[a], zeros) for a, b in pairs]
            adjusted = p if paradigm == "watershed" else holm(p)
            for (a, b), q in zip(pairs, adjusted):
                rows.append({**dict(zip(_keys(paradigm), key)), "measure": measure, "a": a, "b": b,
                             "b - a": (table[b] - table[a]).mean(), "p": q, "significant": q < 0.05})
    return pd.DataFrame(rows)


def control_tests(out):
    """Means of the control experiments, and paired Wilcoxon tests against LLM-MRG with Holm over the
    three controls of each dataset and split."""
    parts = [pd.DataFrame(load_json(p)).assign(dataset=p.parent.name)
             for p in sorted((Path(out) / "region_growing").glob("*/controls.json"))]
    if not parts:
        return None
    rows = []
    for (d, s), g in pd.concat(parts).groupby(["dataset", "split"], sort=False):
        table = g.pivot(index="run", columns="method", values="oa")
        names = ["No region growing", "No coordinates", "Nearest training pixel"]
        p = holm([paired_wilcoxon(table["LLM-MRG"], table[n]) for n in names])
        rows += [{"dataset": d, "split": s, "control": n, "LLM-MRG": table["LLM-MRG"].mean(), "oa": table[n].mean(),
                  "p": q, "significant": q < 0.05} for n, q in zip(names, p)]
    return pd.DataFrame(rows)


def watershed_search(out) -> pd.DataFrame:
    """PSO-WS against GA-WS over the tuning runs: Mann-Whitney U, Holm over the datasets."""
    rows = []
    for path in sorted((Path(out) / "watershed").glob("*/tuning.json")):
        t = load_json(path)
        for q in ("score", "scored", "seconds"):
            a, b = ([r[q] for r in t[m]["runs"]] for m in ("PSO-WS", "GA-WS"))
            rows.append({"dataset": path.parent.name, "quantity": q, "PSO-WS": np.mean(a), "GA-WS": np.mean(b),
                         "p": mann_whitney(a, b)})
    d = pd.DataFrame(rows)
    if len(d):
        d["p"] = d.groupby("quantity")["p"].transform(lambda p: holm(p.values))
    return d


def report(paradigm: str, out="results", save: bool = True) -> None:
    d, folder = load(out, paradigm), Path(out) / paradigm
    frames = {f"mean_{m}": means(d, paradigm, m) for m in _measures(paradigm)}
    frames["tests"] = tests(d, paradigm, out)
    if paradigm == "watershed":
        frames["search"] = watershed_search(out)
    if paradigm == "region_growing" and (c := control_tests(out)) is not None:
        frames["controls"] = c
    for name, f in frames.items():
        print(f"\n{paradigm}: {name}\n{f.round(4).to_string(index=name.startswith('mean'))}")
        if save:
            f.to_csv(folder / f"{name}.csv", index=name.startswith("mean"))
