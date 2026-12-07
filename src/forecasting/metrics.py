"""Forecast accuracy metrics for demand planning evaluation."""

from __future__ import annotations

import numpy as np


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard retail demand forecasting accuracy metrics.

    Returns WAPE (%), MAPE (%), RMSE, MAE, and Bias (units).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    err = yp - yt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))

    total_actual = float(np.sum(np.abs(yt)))
    wape = float((np.sum(abs_err) / total_actual) * 100.0) if total_actual > 1e-9 else 0.0

    non_zero = np.abs(yt) > 1e-9
    if np.any(non_zero):
        mape = float(np.mean(abs_err[non_zero] / np.abs(yt[non_zero])) * 100.0)
    else:
        mape = 0.0

    return {
        "wape": round(wape, 2),
        "mape": round(mape, 2),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "bias": round(bias, 2),
    }
