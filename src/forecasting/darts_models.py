"""Optional unit8co/darts, Prophet, and PyTorch LSTM adapters.

Follows the official ``github.com/unit8co/darts`` ``TimeSeries`` API.
When ``u8darts`` / ``prophet`` / ``torch`` are installed (via ``requirements-ml.txt``),
these forecasters are automatically registered alongside the fast core models.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd

from src.data.walmart_loader import _walmart_holiday_flags
from src.forecasting.base import BaseForecaster, ForecastPoint, ForecastResult

DARTS_AVAILABLE = importlib.util.find_spec("darts") is not None
PROPHET_AVAILABLE = importlib.util.find_spec("prophet") is not None
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


def _df_to_darts_series(history_df: pd.DataFrame):
    from darts import TimeSeries

    df = history_df.sort_values("Date").copy()
    return TimeSeries.from_dataframe(
        df,
        time_col="Date",
        value_cols="Weekly_Units",
        fill_missing_dates=True,
        freq="W-FRI",
    )


class DartsExponentialSmoothingForecaster(BaseForecaster):
    """Darts ExponentialSmoothing wrapper using ``darts.TimeSeries``."""

    name = "darts_ets"
    backend = "unit8co/darts"

    def __init__(self):
        if not DARTS_AVAILABLE:
            raise ImportError("u8darts is not installed. Run: pip install -r requirements-ml.txt")
        self.model = None
        self.sku_id: str = ""
        self.last_date: pd.Timestamp | None = None
        self.residual_std: float = 10.0

    def fit(self, history_df: pd.DataFrame) -> DartsExponentialSmoothingForecaster:
        from darts.models import ExponentialSmoothing

        self.sku_id = str(history_df["sku_id"].iloc[0])
        self.last_date = pd.Timestamp(history_df["Date"].max())
        series = _df_to_darts_series(history_df)
        self.model = ExponentialSmoothing(seasonal_periods=52)
        self.model.fit(series)
        self.residual_std = float(max(1.0, np.std(series.values().ravel()) * 0.12))
        return self

    def predict(self, horizon_weeks: int) -> ForecastResult:
        if self.model is None or self.last_date is None:
            raise RuntimeError("DartsExponentialSmoothingForecaster must be fitted before predict().")

        pred_series = self.model.predict(horizon_weeks, num_samples=200)
        vals = pred_series.all_values(copy=False)[:, 0, :]  # (horizon, samples)
        dates = pd.DatetimeIndex(pred_series.time_index)
        holidays = _walmart_holiday_flags(dates)

        points = []
        for i, dt in enumerate(dates):
            p10, p50, p90 = np.percentile(vals[i], [10, 50, 90])
            points.append(
                ForecastPoint(
                    date=dt.strftime("%Y-%m-%d"),
                    p10=round(max(0.0, float(p10)), 1),
                    p50=round(max(1.0, float(p50)), 1),
                    p90=round(max(1.0, float(p90)), 1),
                    is_holiday=int(holidays[i]),
                )
            )
        return ForecastResult(
            sku_id=self.sku_id,
            model_name=self.name,
            backend=self.backend,
            points=points,
            residual_std=round(self.residual_std, 2),
        )


class DartsProphetForecaster(BaseForecaster):
    """Darts Prophet wrapper for retail seasonality + holiday effects."""

    name = "darts_prophet"
    backend = "unit8co/darts + prophet"

    def __init__(self):
        if not (DARTS_AVAILABLE and PROPHET_AVAILABLE):
            raise ImportError("u8darts and prophet are required. Run: pip install -r requirements-ml.txt")
        self.model = None
        self.sku_id: str = ""
        self.residual_std: float = 10.0

    def fit(self, history_df: pd.DataFrame) -> DartsProphetForecaster:
        from darts.models import Prophet

        self.sku_id = str(history_df["sku_id"].iloc[0])
        series = _df_to_darts_series(history_df)
        self.model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        self.model.fit(series)
        self.residual_std = float(max(1.0, np.std(series.values().ravel()) * 0.12))
        return self

    def predict(self, horizon_weeks: int) -> ForecastResult:
        if self.model is None:
            raise RuntimeError("DartsProphetForecaster must be fitted before predict().")

        pred_series = self.model.predict(horizon_weeks, num_samples=200)
        vals = pred_series.all_values(copy=False)[:, 0, :]
        dates = pd.DatetimeIndex(pred_series.time_index)
        holidays = _walmart_holiday_flags(dates)

        points = []
        for i, dt in enumerate(dates):
            p10, p50, p90 = np.percentile(vals[i], [10, 50, 90])
            points.append(
                ForecastPoint(
                    date=dt.strftime("%Y-%m-%d"),
                    p10=round(max(0.0, float(p10)), 1),
                    p50=round(max(1.0, float(p50)), 1),
                    p90=round(max(1.0, float(p90)), 1),
                    is_holiday=int(holidays[i]),
                )
            )
        return ForecastResult(
            sku_id=self.sku_id,
            model_name=self.name,
            backend=self.backend,
            points=points,
            residual_std=round(self.residual_std, 2),
        )


class DartsLSTMForecaster(BaseForecaster):
    """Darts PyTorch RNNModel (LSTM) forecaster with quantile likelihood."""

    name = "darts_lstm"
    backend = "unit8co/darts + torch"

    def __init__(self, n_epochs: int = 25):
        if not (DARTS_AVAILABLE and TORCH_AVAILABLE):
            raise ImportError("u8darts[torch] is required. Run: pip install -r requirements-ml.txt")
        self.n_epochs = n_epochs
        self.model = None
        self.scaler = None
        self.sku_id: str = ""
        self.residual_std: float = 10.0

    def fit(self, history_df: pd.DataFrame) -> DartsLSTMForecaster:
        from darts.dataprocessing.transformers import Scaler
        from darts.models import RNNModel
        from darts.utils.likelihood_models import QuantileRegression

        self.sku_id = str(history_df["sku_id"].iloc[0])
        raw_series = _df_to_darts_series(history_df)
        self.scaler = Scaler()
        scaled_series = self.scaler.fit_transform(raw_series)

        self.model = RNNModel(
            model="LSTM",
            input_chunk_length=24,
            output_chunk_length=8,
            hidden_dim=32,
            n_rnn_layers=2,
            dropout=0.1,
            n_epochs=self.n_epochs,
            likelihood=QuantileRegression(quantiles=[0.1, 0.5, 0.9]),
            random_state=42,
            pl_trainer_kwargs={"enable_progress_bar": False, "logger": False},
        )
        self.model.fit(scaled_series)
        self.residual_std = float(max(1.0, np.std(raw_series.values().ravel()) * 0.14))
        return self

    def predict(self, horizon_weeks: int) -> ForecastResult:
        if self.model is None or self.scaler is None:
            raise RuntimeError("DartsLSTMForecaster must be fitted before predict().")

        pred_scaled = self.model.predict(horizon_weeks, num_samples=100)
        pred_series = self.scaler.inverse_transform(pred_scaled)
        vals = pred_series.all_values(copy=False)[:, 0, :]
        dates = pd.DatetimeIndex(pred_series.time_index)
        holidays = _walmart_holiday_flags(dates)

        points = []
        for i, dt in enumerate(dates):
            p10, p50, p90 = np.percentile(vals[i], [10, 50, 90])
            points.append(
                ForecastPoint(
                    date=dt.strftime("%Y-%m-%d"),
                    p10=round(max(0.0, float(p10)), 1),
                    p50=round(max(1.0, float(p50)), 1),
                    p90=round(max(1.0, float(p90)), 1),
                    is_holiday=int(holidays[i]),
                )
            )
        return ForecastResult(
            sku_id=self.sku_id,
            model_name=self.name,
            backend=self.backend,
            points=points,
            residual_std=round(self.residual_std, 2),
        )


def get_available_darts_factories() -> dict[str, type[BaseForecaster]]:
    """Return available Darts model factories based on installed optional dependencies."""
    factories: dict[str, type[BaseForecaster]] = {}
    if DARTS_AVAILABLE:
        factories["darts_ets"] = DartsExponentialSmoothingForecaster
        if PROPHET_AVAILABLE:
            factories["darts_prophet"] = DartsProphetForecaster
        if TORCH_AVAILABLE:
            factories["darts_lstm"] = DartsLSTMForecaster
    return factories
