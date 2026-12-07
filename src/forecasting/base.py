"""Base abstractions and result schemas for demand forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ForecastPoint:
    """Single future period forecast with P10/P50/P90 uncertainty bounds."""

    date: str
    p10: float
    p50: float
    p90: float
    is_holiday: int = 0


@dataclass
class ForecastResult:
    """Full forecast output for one SKU."""

    sku_id: str
    model_name: str
    backend: str
    points: list[ForecastPoint]
    residual_std: float
    backtest_metrics: dict[str, float] = field(default_factory=dict)

    @property
    def p50_values(self) -> list[float]:
        return [pt.p50 for pt in self.points]

    @property
    def p90_values(self) -> list[float]:
        return [pt.p90 for pt in self.points]

    @property
    def p10_values(self) -> list[float]:
        return [pt.p10 for pt in self.points]


class BaseForecaster(ABC):
    """Common interface implemented by scikit-learn, statistical, and Darts forecasters."""

    name: str = "base"
    backend: str = "core"

    @abstractmethod
    def fit(self, history_df: pd.DataFrame) -> BaseForecaster:
        """Fit the forecaster on a single SKU's weekly history sorted by Date."""

    @abstractmethod
    def predict(self, horizon_weeks: int) -> ForecastResult:
        """Produce a multi-step forecast with P10, P50, P90 intervals."""
