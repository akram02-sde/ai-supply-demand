"""Pydantic v2 API schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    dataset_source: str
    sku_count: int
    open_orders_count: int
    capabilities: dict[str, bool]


class ForecastPointSchema(BaseModel):
    date: str
    p10: float
    p50: float
    p90: float
    is_holiday: int = 0


class HistoryPointSchema(BaseModel):
    date: str
    weekly_units: int
    weekly_sales: float
    is_holiday: int = 0


class ForecastRequest(BaseModel):
    sku_id: str = Field(..., examples=["STR01-DEPT92"])
    horizon_weeks: int = Field(default=8, ge=1, le=52)
    model_name: str = Field(default="auto", description="'auto' selects the backtest champion per SKU")


class ForecastResponse(BaseModel):
    sku_id: str
    model_name: str
    backend: str
    residual_std: float
    backtest_metrics: dict[str, float]
    available_models: list[str]
    history: list[HistoryPointSchema]
    forecast: list[ForecastPointSchema]
    inventory_assessment: dict


class ReorderEvaluateRequest(BaseModel):
    sku_ids: list[str] | None = Field(default=None, description="Subset of SKUs or null for all SKUs")
    horizon_weeks: int = Field(default=8, ge=1, le=52)
    auto_trigger: bool = True
    force_duplicate: bool = False


class StockAdjustmentRequest(BaseModel):
    on_hand_units: int = Field(..., ge=0)
    on_order_units: int = Field(default=0, ge=0)


class OrderStatusUpdateRequest(BaseModel):
    status: Literal["AUTO_APPROVED", "DISPATCHED", "REJECTED"]


class TrainRequest(BaseModel):
    validation_weeks: int = Field(default=12, ge=4, le=26)
    include_darts: bool = True
