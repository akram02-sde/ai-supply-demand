"""Fast, production-ready time-series forecasters built on scikit-learn, SciPy, and NumPy.

Provides:
- ``QuantileGBRForecaster``: Native quantile HistGradientBoosting (P10/P50/P90) with lag,
  rolling, Fourier seasonality, and Walmart holiday features.
- ``HoltWintersForecaster``: Seasonal additive/multiplicative exponential smoothing with
  empirical residual uncertainty intervals.
- ``RidgeSeasonalForecaster``: Regularized Fourier + lag regression baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.data.walmart_loader import _walmart_holiday_flags
from src.forecasting.base import BaseForecaster, ForecastPoint, ForecastResult


def _future_dates(last_date: pd.Timestamp, horizon_weeks: int) -> pd.DatetimeIndex:
    return pd.date_range(start=last_date + pd.Timedelta(days=7), periods=horizon_weeks, freq="W-FRI")


def _calendar_features(dates: pd.DatetimeIndex, t_indices: np.ndarray) -> np.ndarray:
    week = dates.isocalendar().week.to_numpy(dtype=float)
    is_holiday = _walmart_holiday_flags(dates).astype(float)
    is_q4 = ((week >= 45) & (week <= 52)).astype(float)
    return np.column_stack(
        [
            t_indices,
            np.sin(2 * np.pi * week / 52.0),
            np.cos(2 * np.pi * week / 52.0),
            np.sin(4 * np.pi * week / 52.0),
            np.cos(4 * np.pi * week / 52.0),
            is_holiday,
            is_q4,
        ]
    )


def _build_lag_row(history: list[float], date: pd.Timestamp, t_idx: int) -> np.ndarray:
    arr = np.asarray(history, dtype=float)
    n = len(arr)
    lag1 = arr[-1] if n >= 1 else 0.0
    lag2 = arr[-2] if n >= 2 else lag1
    lag4 = arr[-4] if n >= 4 else lag1
    lag8 = arr[-8] if n >= 8 else lag1
    lag52 = arr[-52] if n >= 52 else float(np.mean(arr[-min(n, 4):]))
    roll4_mean = float(np.mean(arr[-min(n, 4):]))
    roll12_mean = float(np.mean(arr[-min(n, 12):]))
    roll8_std = float(np.std(arr[-min(n, 8):])) if n >= 2 else 0.0

    cal = _calendar_features(pd.DatetimeIndex([date]), np.array([float(t_idx)]))[0]
    return np.concatenate([[lag1, lag2, lag4, lag8, lag52, roll4_mean, roll12_mean, roll8_std], cal])


class QuantileGBRForecaster(BaseForecaster):
    """Gradient Boosted Decision Trees predicting P10, P50, and P90 demand quantiles."""

    name = "gbr_quantile"
    backend = "scikit-learn"

    def __init__(self, max_iter: int = 160, learning_rate: float = 0.06, random_state: int = 42):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.models: dict[float, HistGradientBoostingRegressor] = {}
        self.sku_id: str = ""
        self.history_values: list[float] = []
        self.last_date: pd.Timestamp | None = None
        self.n_obs: int = 0
        self.residual_std: float = 0.0

    def fit(self, history_df: pd.DataFrame) -> QuantileGBRForecaster:
        df = history_df.sort_values("Date").reset_index(drop=True)
        self.sku_id = str(df["sku_id"].iloc[0])
        values = df["Weekly_Units"].to_numpy(dtype=float)
        dates = pd.DatetimeIndex(df["Date"])
        self.history_values = values.tolist()
        self.last_date = dates[-1]
        self.n_obs = len(values)

        start_idx = min(12, max(1, len(values) // 4))
        X_rows = []
        y_rows = []
        for idx in range(start_idx, len(values)):
            X_rows.append(_build_lag_row(self.history_values[:idx], dates[idx], idx))
            y_rows.append(values[idx])

        X = np.vstack(X_rows)
        y = np.asarray(y_rows, dtype=float)

        for q in (0.10, 0.50, 0.90):
            reg = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_depth=4,
                min_samples_leaf=6,
                random_state=self.random_state,
            )
            reg.fit(X, y)
            self.models[q] = reg

        in_sample_p50 = self.models[0.50].predict(X)
        self.residual_std = float(max(1.0, np.std(y - in_sample_p50)))
        return self

    def predict(self, horizon_weeks: int) -> ForecastResult:
        if self.last_date is None or 0.50 not in self.models:
            raise RuntimeError("QuantileGBRForecaster must be fitted before calling predict().")

        fut_dates = _future_dates(self.last_date, horizon_weeks)
        holidays = _walmart_holiday_flags(fut_dates)
        rolling_hist = list(self.history_values)
        points: list[ForecastPoint] = []

        for step in range(horizon_weeks):
            dt = fut_dates[step]
            t_idx = self.n_obs + step
            x_row = _build_lag_row(rolling_hist, dt, t_idx).reshape(1, -1)

            raw_p10 = float(self.models[0.10].predict(x_row)[0])
            raw_p50 = float(self.models[0.50].predict(x_row)[0])
            raw_p90 = float(self.models[0.90].predict(x_row)[0])

            # Ensure monotonic quantiles and widen slightly over longer horizons
            horizon_scale = np.sqrt(1.0 + 0.08 * step)
            p50 = max(1.0, raw_p50)
            half_low = max(self.residual_std * 0.65, p50 - raw_p10) * horizon_scale
            half_high = max(self.residual_std * 0.65, raw_p90 - p50) * horizon_scale

            p10 = max(0.0, p50 - half_low)
            p90 = max(p50, p50 + half_high)

            points.append(
                ForecastPoint(
                    date=dt.strftime("%Y-%m-%d"),
                    p10=round(p10, 1),
                    p50=round(p50, 1),
                    p90=round(p90, 1),
                    is_holiday=int(holidays[step]),
                )
            )
            rolling_hist.append(p50)

        return ForecastResult(
            sku_id=self.sku_id,
            model_name=self.name,
            backend=self.backend,
            points=points,
            residual_std=round(self.residual_std, 2),
        )


class HoltWintersForecaster(BaseForecaster):
    """Triple Exponential Smoothing (Holt-Winters) with 52-week seasonal profile."""

    name = "holt_winters"
    backend = "scipy/numpy"

    def __init__(self, alpha: float = 0.25, beta: float = 0.05, gamma: float = 0.25, season_len: int = 52):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.season_len = season_len
        self.sku_id: str = ""
        self.level: float = 0.0
        self.trend: float = 0.0
        self.seasonals: np.ndarray = np.ones(season_len)
        self.last_date: pd.Timestamp | None = None
        self.n_obs: int = 0
        self.residual_std: float = 0.0
        self.holiday_uplift: float = 1.0

    def fit(self, history_df: pd.DataFrame) -> HoltWintersForecaster:
        df = history_df.sort_values("Date").reset_index(drop=True)
        self.sku_id = str(df["sku_id"].iloc[0])
        y = np.maximum(1.0, df["Weekly_Units"].to_numpy(dtype=float))
        is_hol = df["IsHoliday"].to_numpy(dtype=int) if "IsHoliday" in df.columns else np.zeros(len(y), dtype=int)
        self.last_date = pd.Timestamp(df["Date"].iloc[-1])
        self.n_obs = len(y)

        # Estimate holiday uplift relative to non-holiday weeks
        if np.any(is_hol == 1) and np.any(is_hol == 0):
            ratio = np.median(y[is_hol == 1]) / max(1.0, np.median(y[is_hol == 0]))
            self.holiday_uplift = float(np.clip(ratio, 1.0, 2.2))
        else:
            self.holiday_uplift = 1.15

        m = self.season_len if len(y) >= self.season_len else max(4, len(y) // 2)
        self.season_len = m
        level = float(np.mean(y[:m]))
        trend = float((np.mean(y[m : min(2 * m, len(y))]) - level) / m) if len(y) > m else 0.0
        seasonals = np.array([y[i] / max(1.0, level) for i in range(m)], dtype=float)

        fitted = np.zeros(len(y), dtype=float)
        for t in range(len(y)):
            s_idx = t % m
            prev_s = seasonals[s_idx]
            pred = max(1.0, (level + trend) * prev_s)
            fitted[t] = pred

            new_level = self.alpha * (y[t] / max(0.2, prev_s)) + (1.0 - self.alpha) * (level + trend)
            new_trend = self.beta * (new_level - level) + (1.0 - self.beta) * trend
            new_s = self.gamma * (y[t] / max(1.0, new_level)) + (1.0 - self.gamma) * prev_s

            level, trend = new_level, 0.92 * new_trend  # damped trend
            seasonals[s_idx] = float(np.clip(new_s, 0.35, 3.0))

        self.level = float(level)
        self.trend = float(trend)
        self.seasonals = seasonals
        self.residual_std = float(max(1.0, np.std(y - fitted)))
        return self

    def predict(self, horizon_weeks: int) -> ForecastResult:
        if self.last_date is None:
            raise RuntimeError("HoltWintersForecaster must be fitted before calling predict().")

        fut_dates = _future_dates(self.last_date, horizon_weeks)
        holidays = _walmart_holiday_flags(fut_dates)
        points: list[ForecastPoint] = []
        z90 = 1.2816

        for step in range(horizon_weeks):
            s_idx = (self.n_obs + step) % self.season_len
            base_pred = max(1.0, (self.level + (step + 1) * self.trend) * self.seasonals[s_idx])
            if holidays[step] == 1:
                base_pred *= 0.6 * self.holiday_uplift + 0.4
            sigma = self.residual_std * np.sqrt(1.0 + 0.1 * step)
            points.append(
                ForecastPoint(
                    date=fut_dates[step].strftime("%Y-%m-%d"),
                    p10=round(max(0.0, base_pred - z90 * sigma), 1),
                    p50=round(base_pred, 1),
                    p90=round(base_pred + z90 * sigma, 1),
                    is_holiday=int(holidays[step]),
                )
            )

        return ForecastResult(
            sku_id=self.sku_id,
            model_name=self.name,
            backend=self.backend,
            points=points,
            residual_std=round(self.residual_std, 2),
        )


class RidgeSeasonalForecaster(BaseForecaster):
    """Regularized linear forecaster combining Fourier seasonality, trend, holidays, and lags."""

    name = "ridge_seasonal"
    backend = "scikit-learn"

    def __init__(self, alpha: float = 2.5):
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha)
        self.sku_id: str = ""
        self.history_values: list[float] = []
        self.last_date: pd.Timestamp | None = None
        self.n_obs: int = 0
        self.residual_std: float = 0.0

    def fit(self, history_df: pd.DataFrame) -> RidgeSeasonalForecaster:
        df = history_df.sort_values("Date").reset_index(drop=True)
        self.sku_id = str(df["sku_id"].iloc[0])
        values = df["Weekly_Units"].to_numpy(dtype=float)
        dates = pd.DatetimeIndex(df["Date"])
        self.history_values = values.tolist()
        self.last_date = dates[-1]
        self.n_obs = len(values)

        start_idx = min(12, max(1, len(values) // 4))
        X_rows = [_build_lag_row(self.history_values[:idx], dates[idx], idx) for idx in range(start_idx, len(values))]
        X = self.scaler.fit_transform(np.vstack(X_rows))
        y = values[start_idx:]

        self.model.fit(X, y)
        preds = self.model.predict(X)
        self.residual_std = float(max(1.0, np.std(y - preds)))
        return self

    def predict(self, horizon_weeks: int) -> ForecastResult:
        if self.last_date is None:
            raise RuntimeError("RidgeSeasonalForecaster must be fitted before calling predict().")

        fut_dates = _future_dates(self.last_date, horizon_weeks)
        holidays = _walmart_holiday_flags(fut_dates)
        rolling_hist = list(self.history_values)
        points: list[ForecastPoint] = []
        z90 = 1.2816

        for step in range(horizon_weeks):
            dt = fut_dates[step]
            x_row = _build_lag_row(rolling_hist, dt, self.n_obs + step).reshape(1, -1)
            x_scaled = self.scaler.transform(x_row)
            p50 = max(1.0, float(self.model.predict(x_scaled)[0]))
            sigma = self.residual_std * np.sqrt(1.0 + 0.09 * step)
            points.append(
                ForecastPoint(
                    date=dt.strftime("%Y-%m-%d"),
                    p10=round(max(0.0, p50 - z90 * sigma), 1),
                    p50=round(p50, 1),
                    p90=round(p50 + z90 * sigma, 1),
                    is_holiday=int(holidays[step]),
                )
            )
            rolling_hist.append(p50)

        return ForecastResult(
            sku_id=self.sku_id,
            model_name=self.name,
            backend=self.backend,
            points=points,
            residual_std=round(self.residual_std, 2),
        )
