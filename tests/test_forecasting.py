"""Tests for ML forecasting models, uncertainty intervals, metrics, and registry."""

from pathlib import Path

import numpy as np

from src.data.walmart_loader import generate_synthetic_walmart_data
from src.forecasting.metrics import compute_metrics
from src.forecasting.registry import ModelRegistry
from src.forecasting.sklearn_models import (
    HoltWintersForecaster,
    QuantileGBRForecaster,
    RidgeSeasonalForecaster,
)


def test_compute_metrics_accuracy():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    m = compute_metrics(y_true, y_pred)
    assert m["mae"] == round(20.0 / 3.0, 2)
    assert m["wape"] == round((20.0 / 600.0) * 100.0, 2)
    assert m["bias"] == 0.0


def test_individual_forecasters_monotonic_quantiles():
    ds = generate_synthetic_walmart_data(n_weeks=120, seed=11)
    sku_id = "STR01-DEPT92"
    hist = ds.sales_df[ds.sales_df["sku_id"] == sku_id].copy()

    for model in (QuantileGBRForecaster(), HoltWintersForecaster(), RidgeSeasonalForecaster()):
        fitted = model.fit(hist)
        fc = fitted.predict(horizon_weeks=8)
        assert fc.sku_id == sku_id
        assert len(fc.points) == 8
        for pt in fc.points:
            assert 0.0 <= pt.p10 <= pt.p50 <= pt.p90


def test_model_registry_backtest_save_and_load(tmp_path: Path):
    ds = generate_synthetic_walmart_data(n_weeks=104, seed=21)
    subset = ds.sales_df[ds.sales_df["sku_id"].isin(["STR01-DEPT92", "STR04-DEPT07"])].copy()

    reg = ModelRegistry(artifacts_dir=tmp_path)
    leaderboard = reg.train_all(subset, validation_weeks=10, include_darts=False)

    assert set(leaderboard.keys()) == {"STR01-DEPT92", "STR04-DEPT07"}
    assert reg.registry_path.exists()
    assert reg.leaderboard_path.exists()

    reloaded = ModelRegistry(artifacts_dir=tmp_path)
    assert reloaded.load() is True
    fc = reloaded.predict("STR01-DEPT92", horizon_weeks=6, model_name="auto")
    assert len(fc.points) == 6
    assert "wape" in fc.backtest_metrics
