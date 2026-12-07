"""Application service layer coordinating data, ML models, supply planning, and BI exports."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.config import settings
from src.data.walmart_loader import SkuMetadata, WalmartDataset, load_walmart_dataset
from src.forecasting.base import ForecastResult
from src.forecasting.registry import ModelRegistry
from src.supply_chain.inventory import InventoryAssessment
from src.supply_chain.reorder_engine import AutoReorderEngine, OrderStatus, PurchaseOrder


class SupplyPlanningService:
    """Stateful orchestrator backing FastAPI endpoints and CLI commands."""

    def __init__(
        self,
        raw_dir: Path | None = None,
        artifacts_dir: Path | None = None,
        orders_path: Path | None = None,
        auto_bootstrap: bool = True,
    ):
        self.dataset: WalmartDataset = load_walmart_dataset(raw_dir=raw_dir)
        self.registry = ModelRegistry(artifacts_dir=artifacts_dir)
        self.reorder_engine = AutoReorderEngine(orders_path=orders_path)

        if auto_bootstrap and not self.registry.load():
            self.registry.train_all(
                self.dataset.sales_df,
                validation_weeks=settings.validation_weeks,
            )

    def ensure_trained(self) -> None:
        if not self.registry.models and not self.registry.load():
            self.registry.train_all(
                self.dataset.sales_df,
                validation_weeks=settings.validation_weeks,
            )

    def train(self, validation_weeks: int = 12, include_darts: bool = True) -> dict:
        leaderboard = self.registry.train_all(
            self.dataset.sales_df,
            validation_weeks=validation_weeks,
            include_darts=include_darts,
        )
        return {
            "trained_skus": len(leaderboard),
            "best_model_by_sku": self.registry.best_model_by_sku,
            "leaderboard": leaderboard,
            "capabilities": self.registry.runtime_capabilities(),
        }

    def get_sku_history(self, sku_id: str, limit_weeks: int = 52) -> list[dict]:
        df = self.dataset.sales_df
        sub = df[df["sku_id"] == sku_id].sort_values("Date").tail(limit_weeks)
        if sub.empty:
            raise KeyError(f"SKU '{sku_id}' not found.")
        return [
            {
                "date": pd.Timestamp(row["Date"]).strftime("%Y-%m-%d"),
                "weekly_units": int(row["Weekly_Units"]),
                "weekly_sales": float(row["Weekly_Sales"]),
                "is_holiday": int(row["IsHoliday"]),
            }
            for _, row in sub.iterrows()
        ]

    def forecast_sku(
        self,
        sku_id: str,
        horizon_weeks: int = 8,
        model_name: str = "auto",
    ) -> tuple[ForecastResult, InventoryAssessment]:
        self.ensure_trained()
        if sku_id not in self.dataset.sku_master:
            raise KeyError(f"SKU '{sku_id}' not found.")

        forecast = self.registry.predict(sku_id, horizon_weeks=horizon_weeks, model_name=model_name)
        from src.supply_chain.inventory import assess_sku_inventory

        assessment = assess_sku_inventory(self.dataset.sku_master[sku_id], forecast)
        return forecast, assessment

    def update_sku_inventory(self, sku_id: str, on_hand_units: int, on_order_units: int) -> SkuMetadata:
        if sku_id not in self.dataset.sku_master:
            raise KeyError(f"SKU '{sku_id}' not found.")
        current = self.dataset.sku_master[sku_id]
        updated = replace(current, on_hand_units=on_hand_units, on_order_units=on_order_units)
        self.dataset.sku_master[sku_id] = updated
        return updated

    def evaluate_all_skus(
        self,
        sku_ids: list[str] | None = None,
        horizon_weeks: int = 8,
        auto_trigger: bool = False,
        force_duplicate: bool = False,
    ) -> tuple[list[InventoryAssessment], list[PurchaseOrder]]:
        self.ensure_trained()
        target_ids = sku_ids or list(self.dataset.sku_master.keys())
        target_skus: dict[str, SkuMetadata] = {}
        forecasts: dict[str, ForecastResult] = {}

        for sid in target_ids:
            if sid not in self.dataset.sku_master:
                raise KeyError(f"SKU '{sid}' not found.")
            target_skus[sid] = self.dataset.sku_master[sid]
            forecasts[sid] = self.registry.predict(sid, horizon_weeks=horizon_weeks, model_name="auto")

        return self.reorder_engine.evaluate_and_trigger(
            skus=target_skus,
            forecasts=forecasts,
            auto_trigger=auto_trigger,
            force_duplicate=force_duplicate,
        )

    def update_order_status(self, po_id: str, status: OrderStatus) -> PurchaseOrder:
        return self.reorder_engine.update_order_status(po_id, status)

    def build_bi_dataframe(self, dataset_name: str, horizon_weeks: int = 8) -> pd.DataFrame:
        """Build flat analytical tables optimized for Power BI & Tableau ingestion."""
        self.ensure_trained()
        if dataset_name == "inventory":
            assessments, _ = self.evaluate_all_skus(horizon_weeks=horizon_weeks, auto_trigger=False)
            return pd.DataFrame([a.to_dict() for a in assessments])

        if dataset_name == "forecasts":
            rows = []
            for sid, meta in self.dataset.sku_master.items():
                fc = self.registry.predict(sid, horizon_weeks=horizon_weeks, model_name="auto")
                for pt in fc.points:
                    rows.append(
                        {
                            "sku_id": sid,
                            "store": meta.store,
                            "dept": meta.dept,
                            "category": meta.category,
                            "model_name": fc.model_name,
                            "forecast_date": pt.date,
                            "p10_units": pt.p10,
                            "p50_units": pt.p50,
                            "p90_units": pt.p90,
                            "predicted_revenue_usd": round(pt.p50 * meta.unit_price, 2),
                            "is_holiday": pt.is_holiday,
                        }
                    )
            return pd.DataFrame(rows)

        if dataset_name == "reorders":
            orders = [o.to_dict() for o in self.reorder_engine.orders]
            if not orders:
                return pd.DataFrame(
                    columns=[
                        "po_id", "created_at", "sku_id", "store", "dept", "category",
                        "supplier_name", "order_units", "unit_cost", "estimated_cost",
                        "expected_delivery_weeks", "urgency", "status", "trigger_reason", "model_used",
                    ]
                )
            return pd.DataFrame(orders)

        raise ValueError(f"Unknown BI dataset '{dataset_name}'. Choose from: inventory, forecasts, reorders.")
