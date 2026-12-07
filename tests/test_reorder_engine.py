"""Tests for safety stock, ROP, EOQ, and automated Purchase Order triggering."""

from dataclasses import replace
from pathlib import Path

from src.data.walmart_loader import SkuMetadata
from src.forecasting.base import ForecastPoint, ForecastResult
from src.supply_chain.inventory import assess_sku_inventory
from src.supply_chain.reorder_engine import AutoReorderEngine


def _sample_sku(on_hand: int, on_order: int = 0) -> SkuMetadata:
    return SkuMetadata(
        sku_id="STR01-DEPT92",
        store=1,
        dept=92,
        store_type="A",
        store_size=150000,
        category="Pantry & Dry Grocery",
        supplier_name="Global Foods Wholesale",
        unit_price=6.40,
        unit_cost=3.60,
        on_hand_units=on_hand,
        on_order_units=on_order,
        lead_time_weeks=2.0,
        lead_time_std_weeks=0.4,
        service_level=0.95,
        ordering_cost=95.0,
        holding_cost_rate=0.20,
        moq=50,
    )


def _sample_forecast(weekly_p50: float = 1000.0) -> ForecastResult:
    points = [
        ForecastPoint(
            date=f"2026-12-0{i+1}",
            p10=weekly_p50 * 0.85,
            p50=weekly_p50,
            p90=weekly_p50 * 1.15,
        )
        for i in range(8)
    ]
    return ForecastResult(
        sku_id="STR01-DEPT92",
        model_name="gbr_quantile",
        backend="scikit-learn",
        points=points,
        residual_std=80.0,
    )


def test_low_stock_triggers_critical_reorder():
    sku = _sample_sku(on_hand=900, on_order=0)
    fc = _sample_forecast(1000.0)
    assessment = assess_sku_inventory(sku, fc)

    assert assessment.lead_time_demand == 2000.0
    assert assessment.safety_stock > 0
    assert assessment.reorder_point > 2000.0
    assert assessment.reorder_triggered is True
    assert assessment.urgency == "CRITICAL"
    assert assessment.recommended_order_units >= assessment.eoq
    assert assessment.recommended_order_units % sku.moq == 0


def test_healthy_stock_does_not_trigger_reorder():
    sku = _sample_sku(on_hand=8000, on_order=0)
    fc = _sample_forecast(1000.0)
    assessment = assess_sku_inventory(sku, fc)

    assert assessment.reorder_triggered is False
    assert assessment.urgency == "HEALTHY"
    assert assessment.recommended_order_units == 0


def test_auto_reorder_engine_deduplication_and_status_updates(tmp_path: Path):
    orders_file = tmp_path / "orders.json"
    engine = AutoReorderEngine(orders_path=orders_file, auto_approve_max_cost=50000.0)

    low_sku = _sample_sku(on_hand=800)
    healthy_sku = replace(_sample_sku(on_hand=9000), sku_id="STR01-DEPT38", dept=38)

    fc_low = _sample_forecast(1000.0)
    fc_healthy = replace_fc_sku(_sample_forecast(1000.0), "STR01-DEPT38")

    skus = {low_sku.sku_id: low_sku, healthy_sku.sku_id: healthy_sku}
    forecasts = {low_sku.sku_id: fc_low, healthy_sku.sku_id: fc_healthy}

    _, created_first = engine.evaluate_and_trigger(skus, forecasts, auto_trigger=True)
    assert len(created_first) == 1
    assert created_first[0].sku_id == "STR01-DEPT92"
    assert created_first[0].status == "AUTO_APPROVED"

    # Second run without force_duplicate must not duplicate open PO
    _, created_second = engine.evaluate_and_trigger(skus, forecasts, auto_trigger=True)
    assert len(created_second) == 0

    # Status update persists cleanly
    po_id = created_first[0].po_id
    updated = engine.update_order_status(po_id, "DISPATCHED")
    assert updated.status == "DISPATCHED"

    reloaded = AutoReorderEngine(orders_path=orders_file)
    assert len(reloaded.orders) == 1
    assert reloaded.orders[0].status == "DISPATCHED"


def replace_fc_sku(fc: ForecastResult, new_sku: str) -> ForecastResult:
    return ForecastResult(
        sku_id=new_sku,
        model_name=fc.model_name,
        backend=fc.backend,
        points=fc.points,
        residual_std=fc.residual_std,
    )
