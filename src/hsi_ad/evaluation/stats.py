"""Statistical tests of Ch. 5.

The replicate unit inside a scene is the split (n = 5 split-level means), not the run. Primary
claim: one-sided paired t-test at df = 4 (critical t = 2.132 at 95%), cross-checked by the
Wilcoxon signed-rank test, with Holm's step-down correction over the 4 strands x 5 scenes = 20
p-values per metric. Effect sizes: mean difference with a 95% CI and Cohen's d.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats


def paired_test(enhanced: Sequence[float], baseline: Sequence[float], alpha: float = 0.05) -> Dict[str, float]:
    e, b = np.asarray(enhanced, float), np.asarray(baseline, float)
    d = e - b
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1)) if n > 1 else 0.0
    out = {"n": n, "mean_diff": mean, "sd_diff": sd, "df": n - 1,
           "t_crit": float(stats.t.ppf(1 - alpha, n - 1)) if n > 1 else float("nan")}
    if n < 2 or sd == 0:
        # deterministic pairs (e.g. LLM-MRG vs MRG within a split): t undefined
        out.update(t=float("nan"), p_t=float("nan"), cohens_d=float("nan"),
                   ci_low=mean, ci_high=mean)
    else:
        t = mean / (sd / np.sqrt(n))
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        out.update(t=float(t), p_t=float(stats.t.sf(t, n - 1)), cohens_d=mean / sd,
                   ci_low=mean - half, ci_high=mean + half)
    if n >= 1 and np.any(d != 0):
        w = stats.wilcoxon(e, b, alternative="two-sided", zero_method="wilcox")
        out.update(W=float(w.statistic), p_wilcoxon=float(w.pvalue))
    else:
        out.update(W=float("nan"), p_wilcoxon=float("nan"))
    out["significant_t"] = bool(out["t"] > out["t_crit"]) if np.isfinite(out["t"]) else False
    out["effect"] = effect_label(out["cohens_d"])
    return out


def effect_label(d: float) -> str:
    if not np.isfinite(d):
        return "n/a"
    d = abs(d)
    return "large" if d >= 0.8 else "moderate" if d >= 0.5 else "small"


def holm(pvalues: Sequence[float], alpha: float = 0.05) -> List[bool]:
    """Holm step-down: sorted p_(i) is compared with alpha / (m - i + 1); stop at the first failure."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    reject = np.zeros(m, dtype=bool)
    for rank, idx in enumerate(order, start=1):
        if np.isfinite(p[idx]) and p[idx] <= alpha / (m - rank + 1):
            reject[idx] = True
        else:
            break
    return reject.tolist()


def variance_components(grid: np.ndarray) -> Dict[str, float]:
    """grid: (n_splits, n_runs) of OA. Within-split (algorithmic) vs across-split (data) variance."""
    g = np.asarray(grid, float)
    return {"within_split_sd": float(np.sqrt(g.var(axis=1, ddof=1).mean())) if g.shape[1] > 1 else 0.0,
            "across_split_sd": float(g.mean(axis=1).std(ddof=1)) if g.shape[0] > 1 else 0.0,
            "grand_mean": float(g.mean())}
