"""Turn runner output into the split-level comparison of Ch. 5.

For each (paradigm, dataset, metric): average the run seeds inside each split, pair the five
split means of the automated method with those of its opponent, run the one-sided paired t-test
and Wilcoxon test, then apply Holm's correction across every comparison in the table
(4 strands x 5 scenes = 20 per metric in the full study).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from ..evaluation.stats import holm, paired_test, variance_components

SCALAR = ["oa", "aa", "kappa", "miou", "mf1", "purity"]


def load_results(paths: Iterable[Path]) -> pd.DataFrame:
    rows = []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            row = {k: r[k] for k in ("paradigm", "dataset", "split_kind", "split_seed", "method", "run_seed", "k")}
            row.update({m: r["metrics"].get(m) for m in SCALAR})
            rows.append(row)
    return pd.DataFrame(rows)


def compare(df: pd.DataFrame, enhanced: str, opponent: str = "baseline", metric: str = "oa",
            alpha: float = 0.05) -> pd.DataFrame:
    keys = ["paradigm", "dataset", "split_kind", "k"]
    split_means = df.groupby(keys + ["method", "split_seed"], dropna=False)[metric].mean().reset_index()
    out = []
    for g, sub in split_means.groupby(keys, dropna=False):
        e = sub[sub.method == enhanced].set_index("split_seed")[metric]
        o = sub[sub.method == opponent].set_index("split_seed")[metric]
        common = e.index.intersection(o.index)
        if len(common) == 0:
            continue
        res = paired_test(e[common].values, o[common].values, alpha)
        grid = df[(df.method == enhanced) & np.all([df[k] == v if pd.notna(v) else df[k].isna() for k, v in zip(keys, g)], axis=0)]
        grid = grid.pivot_table(index="split_seed", columns="run_seed", values=metric).values
        out.append({**dict(zip(keys, g)), "enhanced": enhanced, "opponent": opponent, "metric": metric,
                    **res, **variance_components(grid)})
    table = pd.DataFrame(out)
    if not table.empty:
        p = table["p_t"].fillna(table["p_wilcoxon"]).fillna(1.0)
        table["holm_reject"] = holm(p.values, alpha)
    return table
