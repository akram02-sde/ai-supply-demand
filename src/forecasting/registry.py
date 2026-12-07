"""Model registry, automated backtesting, model selection, and artifact persistence."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import joblib
import pandas as pd

from src.config import settings
from src.forecasting.base import BaseForecaster, ForecastResult
from src.forecasting.darts_models import (
    DARTS_AVAILABLE,
    PROPHET_AVAILABLE,
    TORCH_AVAILABLE,
    get_available_darts_factories,
)
from src.forecasting.metrics import compute_metrics
from src.forecasting.sklearn_models import (
    HoltWintersForecaster,
    QuantileGBRForecaster,
    RidgeSeasonalForecaster,
)


def get_model_factories(include_darts: bool = True) -> dict[str, Callable[[], BaseForecaster]]:
    """Return dictionary of all registered demand forecasting model factories."""
    factories: dict[str, Callable[[], BaseForecaster]] = {
        "gbr_quantile": QuantileGBRForecaster,
        "holt_winters": HoltWintersForecaster,
        "ridge_seasonal": RidgeSeasonalForecaster,
    }
    if include_darts:
        factories.update(get_available_darts_factories())
    return factories


class ModelRegistry:
    """Trains, evaluates, persists, and serves multi-model demand forecasters per SKU."""

    def __init__(self, artifacts_dir: Path | None = None):
        self.artifacts_dir = artifacts_dir or settings.artifacts_dir
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        # {sku_id: {model_name: fitted_model}}
        self.models: dict[str, dict[str, BaseForecaster]] = {}
        # {sku_id: best_model_name}
        self.best_model_by_sku: dict[str, str] = {}
        # {sku_id: {model_name: metrics_dict}}
        self.leaderboard: dict[str, dict[str, dict[str, float]]] = {}

    @property
    def registry_path(self) -> Path:
        return self.artifacts_dir / "model_registry.joblib"

    @property
    def leaderboard_path(self) -> Path:
        return self.artifacts_dir / "backtest_leaderboard.json"

    def runtime_capabilities(self) -> dict[str, bool]:
        return {
            "scikit_learn": True,
            "darts": DARTS_AVAILABLE,
            "prophet": PROPHET_AVAILABLE,
            "pytorch_lstm": TORCH_AVAILABLE,
        }

    def train_all(
        self,
        sales_df: pd.DataFrame,
        validation_weeks: int = 12,
        include_darts: bool = True,
    ) -> dict[str, dict[str, dict[str, float]]]:
        """Backtest all candidate models on every SKU, choose the champion, and refit on full data."""
        factories = get_model_factories(include_darts=include_darts)
        self.models.clear()
        self.best_model_by_sku.clear()
        self.leaderboard.clear()

        for sku_id, sku_df in sales_df.groupby("sku_id"):
            sku_df = sku_df.sort_values("Date").reset_index(drop=True)
            val_len = min(validation_weeks, max(4, len(sku_df) // 5))
            train_df = sku_df.iloc[:-val_len].copy()
            val_df = sku_df.iloc[-val_len:].copy()
            y_val = val_df["Weekly_Units"].to_numpy(dtype=float)

            sku_metrics: dict[str, dict[str, float]] = {}
            fitted_models: dict[str, BaseForecaster] = {}

            for model_name, factory in factories.items():
                try:
                    # 1. Backtest on holdout window
                    bt_model = factory().fit(train_df)
                    bt_pred = bt_model.predict(val_len)
                    metrics = compute_metrics(y_val, bt_pred.p50_values)
                    sku_metrics[model_name] = metrics

                    # 2. Refit champion/candidate on full history
                    full_model = factory().fit(sku_df)
                    fitted_models[model_name] = full_model
                except Exception:
                    continue

            if not fitted_models:
                raise RuntimeError(f"All candidate models failed to train for SKU {sku_id}.")

            best_name = min(
                sku_metrics.keys(),
                key=lambda m: (sku_metrics[m]["wape"], sku_metrics[m]["rmse"]),
            )
            self.models[str(sku_id)] = fitted_models
            self.best_model_by_sku[str(sku_id)] = best_name
            self.leaderboard[str(sku_id)] = sku_metrics

        self.save()
        return self.leaderboard

    def predict(
        self,
        sku_id: str,
        horizon_weeks: int = 8,
        model_name: str = "auto",
    ) -> ForecastResult:
        """Generate forecast for ``sku_id`` using either champion ('auto') or a specific model."""
        if sku_id not in self.models:
            raise KeyError(f"No trained models found for SKU '{sku_id}'.")

        chosen = self.best_model_by_sku[sku_id] if model_name in ("auto", "", None) else model_name
        if chosen not in self.models[sku_id]:
            available = sorted(self.models[sku_id].keys())
            raise KeyError(f"Model '{chosen}' unavailable for SKU '{sku_id}'. Available: {available}")

        result = self.models[sku_id][chosen].predict(horizon_weeks)
        result.backtest_metrics = self.leaderboard.get(sku_id, {}).get(chosen, {})
        return result

    def save(self) -> None:
        payload = {
            "models": self.models,
            "best_model_by_sku": self.best_model_by_sku,
            "leaderboard": self.leaderboard,
        }
        joblib.dump(payload, self.registry_path)
        self.leaderboard_path.write_text(
            json.dumps(
                {
                    "best_model_by_sku": self.best_model_by_sku,
                    "leaderboard": self.leaderboard,
                    "capabilities": self.runtime_capabilities(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def load(self) -> bool:
        if not self.registry_path.exists():
            return False
        payload = joblib.load(self.registry_path)
        self.models = payload["models"]
        self.best_model_by_sku = payload["best_model_by_sku"]
        self.leaderboard = payload["leaderboard"]
        return True
