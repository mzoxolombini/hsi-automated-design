"""Performance measures (Ch. 6): OA, AA, kappa, mF1, region purity, MSE and PSNR."""
from __future__ import annotations

from typing import Dict

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """OA and AA in %, kappa and mF1 in [0, 1], over the classes present in ``y_true``."""
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    k = int(max(y_true.max(), y_pred.max())) + 1
    m = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k).astype(float)
    n, hit, true, pred = m.sum(), np.diag(m), m.sum(axis=1), m.sum(axis=0)
    present = true > 0
    oa, chance = hit.sum() / n, (true * pred).sum() / n ** 2
    f1 = 2 * hit[present] / (true[present] + pred[present])
    return {"oa": 100 * oa, "aa": 100 * float((hit[present] / true[present]).mean()),
            "kappa": float((oa - chance) / (1 - chance)) if chance < 1 else 1.0, "mf1": float(f1.mean())}


def purity(gt: np.ndarray, regions: np.ndarray) -> float:
    """OA reached if every region received its best single label (an upper bound on OA)."""
    lab = gt > 0
    r = np.unique(regions[lab], return_inverse=True)[1]
    k = int(gt.max()) + 1
    return float(np.bincount(r * k + gt[lab], minlength=(r.max() + 1) * k).reshape(-1, k).max(axis=1).sum() / lab.sum())


def mse_psnr(image: np.ndarray, reconstruction: np.ndarray) -> Dict[str, float]:
    mse = float(np.mean((image.astype(float) - reconstruction) ** 2))
    return {"mse": mse, "psnr": float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else float("inf")}
