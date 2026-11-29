"""Scope item 4: OA, AA, mIoU, per-class F1, macro F1, plus region purity (Ch. 5).

All measures come from one confusion matrix over the evaluated pixels. Classes are 1..C;
label 0 (unlabelled) never appears in the evaluated pixels. Latency and energy are out of scope.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    M = np.zeros((n_classes, n_classes), dtype=np.int64)
    ok = (y_true >= 1) & (y_true <= n_classes) & (y_pred >= 1) & (y_pred <= n_classes)
    np.add.at(M, (y_true[ok] - 1, y_pred[ok] - 1), 1)
    return M


def region_purity(y_true: np.ndarray, regions: np.ndarray) -> float:
    """(1/N) sum_k max_c |R_k ∩ G_c|: the best OA reachable with one label per region.

    Pixels in region 0 are treated as singleton regions (always pure)."""
    y_true = np.asarray(y_true).ravel()
    regions = np.asarray(regions).ravel()
    n = len(y_true)
    if n == 0:
        return float("nan")
    singles = int((regions == 0).sum())
    r, t = regions[regions > 0], y_true[regions > 0]
    if r.size == 0:
        return 1.0
    _, r_idx = np.unique(r, return_inverse=True)
    counts = np.zeros((r_idx.max() + 1, int(t.max()) + 1), dtype=np.int64)
    np.add.at(counts, (r_idx, t), 1)
    return float((counts.max(axis=1).sum() + singles) / n)


def segmentation_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int,
                         regions: Optional[np.ndarray] = None) -> Dict[str, object]:
    M = confusion(np.asarray(y_true), np.asarray(y_pred), n_classes)
    N = M.sum()
    tp = np.diag(M).astype(float)
    support = M.sum(axis=1).astype(float)
    predicted = M.sum(axis=0).astype(float)
    present = support > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(precision + np.nan_to_num(recall) > 0,
                      2 * precision * np.nan_to_num(recall) / (precision + np.nan_to_num(recall)), 0.0)
        union = support + predicted - tp
        iou = np.where(union > 0, tp / union, np.nan)
    oa = float(tp.sum() / N) if N else float("nan")
    pe = float((support * predicted).sum() / N ** 2) if N else float("nan")
    out = {
        "oa": oa,
        "aa": float(np.nanmean(recall[present])) if present.any() else float("nan"),
        "kappa": float((oa - pe) / (1 - pe)) if N and pe < 1 else float("nan"),
        "miou": float(np.nanmean(iou[present])) if present.any() else float("nan"),
        "per_class_f1": f1.tolist(),
        "mf1": float(f1[present].mean()) if present.any() else float("nan"),
        "n_eval": int(N),
    }
    if regions is not None:
        out["purity"] = region_purity(y_true, regions)
    return out
