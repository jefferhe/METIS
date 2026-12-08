from __future__ import annotations

import numpy as np
import pandas as pd


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    sx = np.std(x)
    sy = np.std(y)
    if sx == 0 or sy == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    xr = pd.Series(x).rank(method="average").to_numpy()
    yr = pd.Series(y).rank(method="average").to_numpy()
    return pearson_corr(xr, yr)


def icir(values: list[float] | np.ndarray, annualization: float | None = None) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return float("nan")
    std = np.std(arr, ddof=1)
    if std == 0:
        return float("nan")
    out = float(np.mean(arr) / std)
    if annualization is not None:
        out *= float(np.sqrt(annualization))
    return out
