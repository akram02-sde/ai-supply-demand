"""FastAPI application exposing demand forecasting, auto-reorder engine, BI exports, and dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from src.api.schemas import (
    ForecastPointSchema,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    HistoryPointSchema,
    OrderStatusUpdateRequest,
    ReorderEvaluateRequest,
    StockAdjustmentRequest,
    TrainRequest,
)
from src.api.service import SupplyPlanningService
from src.config import settings

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(service: SupplyPlanningService | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    state_service = service

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "service", None) is None:
            app.state.service = state_service or SupplyPlanningService(auto_bootstrap=True)
        yield

    app = FastAPI(
        title=settings.project_name,
        version=settings.api_version,
        description=(
            "End-to-end AI Demand Forecasting (Darts / Prophet / LSTM / Quantile GBR) "
            "and Automated Supply Planning & Purchase Order Engine."
        ),
        lifespan=lifespan,
    )
    if state_service is not None:
        app.state.service = state_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_svc() -> SupplyPlanningService:
        if getattr(app.state, "service", None) is None:
            app.state.service = SupplyPlanningService(auto_bootstrap=True)
        return app.state.service

    @app.get("/", include_in_schema=False)
    async def serve_dashboard():
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return JSONResponse({"message": "Dashboard static file not found. Visit /docs for API."})
        return FileResponse(index_file)

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health():
        svc = get_svc()
        open_orders = sum(
            1 for o in svc.reorder_engine.orders if o.status in ("PENDING_APPROVAL", "AUTO_APPROVED")
        )
        return HealthResponse(
            status="healthy",
            dataset_source=svc.dataset.source,
            sku_count=len(svc.dataset.sku_master),
            open_orders_count=open_orders,
            capabilities=svc.registry.runtime_capabilities(),
        )

    @app.get("/api/v1/skus", tags=["Inventory & SKUs"])
    async def list_skus(horizon_weeks: int = Query(default=8, ge=1, le=52)):
        svc = get_svc()
        assessments, _ = svc.evaluate_all_skus(horizon_weeks=horizon_weeks, auto_trigger=False)
        items = []
        for a in assessments:
            meta = svc.dataset.sku_master[a.sku_id]
            d = a.to_dict()
            d["unit_price"] = meta.unit_price
            d["unit_cost"] = meta.unit_cost
            d["store_type"] = meta.store_type
            d["moq"] = meta.moq
            items.append(d)
        return {"count": len(items), "skus": items}

    @app.get("/api/v1/skus/{sku_id}", response_model=ForecastResponse, tags=["Inventory & SKUs"])
    async def get_sku_detail(
        sku_id: str,
        horizon_weeks: int = Query(default=8, ge=1, le=52),
        model_name: str = Query(default="auto"),
    ):
        svc = get_svc()
        try:
            forecast, assessment = svc.forecast_sku(sku_id, horizon_weeks=horizon_weeks, model_name=model_name)
            history = svc.get_sku_history(sku_id, limit_weeks=52)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return ForecastResponse(
            sku_id=sku_id,
            model_name=forecast.model_name,
            backend=forecast.backend,
            residual_std=forecast.residual_std,
            backtest_metrics=forecast.backtest_metrics,
            available_models=sorted(svc.registry.models[sku_id].keys()),
            history=[HistoryPointSchema(**h) for h in history],
            forecast=[ForecastPointSchema(**asdict(p)) for p in forecast.points],
            inventory_assessment=assessment.to_dict(),
        )

    @app.patch("/api/v1/skus/{sku_id}/inventory", tags=["Inventory & SKUs"])
    async def update_sku_stock(sku_id: str, payload: StockAdjustmentRequest):
        svc = get_svc()
        try:
            updated = svc.update_sku_inventory(sku_id, payload.on_hand_units, payload.on_order_units)
            _, assessment = svc.forecast_sku(sku_id, horizon_weeks=settings.default_horizon_weeks)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"sku": updated.to_dict(), "assessment": assessment.to_dict()}

    @app.post("/api/v1/forecast", response_model=ForecastResponse, tags=["Forecasting"])
    async def run_forecast(payload: ForecastRequest):
        svc = get_svc()
        try:
            forecast, assessment = svc.forecast_sku(
                payload.sku_id,
                horizon_weeks=payload.horizon_weeks,
                model_name=payload.model_name,
            )
            history = svc.get_sku_history(payload.sku_id, limit_weeks=52)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return ForecastResponse(
            sku_id=payload.sku_id,
            model_name=forecast.model_name,
            backend=forecast.backend,
            residual_std=forecast.residual_std,
            backtest_metrics=forecast.backtest_metrics,
            available_models=sorted(svc.registry.models[payload.sku_id].keys()),
            history=[HistoryPointSchema(**h) for h in history],
            forecast=[ForecastPointSchema(**asdict(p)) for p in forecast.points],
            inventory_assessment=assessment.to_dict(),
        )

    @app.get("/api/v1/models/leaderboard", tags=["Forecasting"])
    async def get_leaderboard():
        svc = get_svc()
        svc.ensure_trained()
        return {
            "capabilities": svc.registry.runtime_capabilities(),
            "best_model_by_sku": svc.registry.best_model_by_sku,
            "leaderboard": svc.registry.leaderboard,
        }

    @app.post("/api/v1/models/train", tags=["Forecasting"])
    async def trigger_training(payload: TrainRequest):
        svc = get_svc()
        return svc.train(
            validation_weeks=payload.validation_weeks,
            include_darts=payload.include_darts,
        )

    @app.post("/api/v1/reorder/evaluate", tags=["Auto-Reorder Engine"])
    async def evaluate_and_reorder(payload: ReorderEvaluateRequest):
        svc = get_svc()
        try:
            assessments, created_orders = svc.evaluate_all_skus(
                sku_ids=payload.sku_ids,
                horizon_weeks=payload.horizon_weeks,
                auto_trigger=payload.auto_trigger,
                force_duplicate=payload.force_duplicate,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return {
            "evaluated_count": len(assessments),
            "triggered_count": sum(1 for a in assessments if a.reorder_triggered),
            "new_purchase_orders_created": len(created_orders),
            "new_orders": [o.to_dict() for o in created_orders],
            "assessments": [a.to_dict() for a in assessments],
        }

    @app.get("/api/v1/reorder/orders", tags=["Auto-Reorder Engine"])
    async def list_purchase_orders():
        svc = get_svc()
        return {
            "count": len(svc.reorder_engine.orders),
            "orders": [o.to_dict() for o in svc.reorder_engine.orders],
        }

    @app.patch("/api/v1/reorder/orders/{po_id}", tags=["Auto-Reorder Engine"])
    async def update_purchase_order(po_id: str, payload: OrderStatusUpdateRequest):
        svc = get_svc()
        try:
            updated = svc.update_order_status(po_id, payload.status)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"order": updated.to_dict()}

    @app.get("/api/v1/bi/export/{dataset}", tags=["Power BI & Tableau"])
    async def export_bi_dataset(
        dataset: Literal["inventory", "forecasts", "reorders"],
        format: Literal["csv", "json"] = Query(default="csv"),
        horizon_weeks: int = Query(default=8, ge=1, le=52),
    ):
        svc = get_svc()
        df = svc.build_bi_dataframe(dataset, horizon_weeks=horizon_weeks)
        if format == "json":
            return {"dataset": dataset, "row_count": len(df), "rows": df.to_dict(orient="records")}
        csv_body = df.to_csv(index=False)
        return PlainTextResponse(
            content=csv_body,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="walmart_{dataset}.csv"'},
        )

    return app


app = create_app()
