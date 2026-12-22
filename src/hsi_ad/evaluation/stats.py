"""Statistical tests and matched-budget references (Ch. 6, 8 and 9). Significance level 0.05."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
from scipy import stats
from scipy.special import gammaln


def paired_wilcoxon(a: Sequence[float], b: Sequence[float], zeros: str = "wilcox") -> float:
    """Two-sided paired Wilcoxon signed-rank test. ``zeros='zsplit'`` splits zero differences
    evenly between the two signs (edge detection)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if not np.any(d):
        return 1.0
    return float(stats.wilcoxon(d, zero_method=zeros, alternative="two-sided").pvalue)


def mann_whitney(a: Sequence[float], b: Sequence[float]) -> float:
    if np.ptp(np.concatenate([a, b])) == 0:
        return 1.0
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def holm(p: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the order given."""
    p = np.asarray(p, float)
    order, m = np.argsort(p), len(p)
    adjusted, running = np.empty(m), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def random_beats(better: int, total: int, budget: int) -> float:
    """P(the best of ``budget`` designs drawn without replacement is one of the ``better`` designs):
    1 - C(N-k, n) / C(N, n)."""
    if better <= 0 or budget <= 0:
        return 0.0
    if total - better < budget:
        return 1.0

    def lc(n, k):
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)

    return float(-np.expm1(lc(total - better, budget) - lc(total, budget)))
