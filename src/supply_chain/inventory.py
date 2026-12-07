"""Inventory policy calculations: Safety Stock, Reorder Point (ROP), EOQ, and Stockout Risk."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

from scipy.stats import norm

from src.data.walmart_loader import SkuMetadata
from src.forecasting.base import ForecastResult

UrgencyTier = Literal["CRITICAL", "HIGH", "WATCH", "HEALTHY"]


@dataclass
class InventoryAssessment:
    """Comprehensive supply planning evaluation for a single SKU."""

    sku_id: str
    store: int
    dept: int
    category: str
    supplier_name: str
    model_used: str
    on_hand_units: int
    on_order_units: int
    inventory_position: int
    lead_time_weeks: float
    service_level: float
    avg_weekly_forecast: float
    lead_time_demand: float
    safety_stock: float
    reorder_point: float
    eoq: int
    days_of_supply: float
    stockout_risk_pct: float
    urgency: UrgencyTier
    reorder_triggered: bool
    recommended_order_units: int
    estimated_order_cost: float
    trigger_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _integrate_over_lead_time(values: list[float], lead_time_weeks: float) -> float:
    """Sum forecasted weekly values over a continuous lead time in weeks."""
    if not values or lead_time_weeks <= 0:
        return 0.0
    full_weeks = int(math.floor(lead_time_weeks))
    frac = lead_time_weeks - full_weeks
    total = sum(values[:full_weeks])
    if frac > 0:
        idx = min(full_weeks, len(values) - 1)
        total += frac * values[idx]
    return float(total)


def assess_sku_inventory(
    sku: SkuMetadata,
    forecast: ForecastResult,
) -> InventoryAssessment:
    """Compute Safety Stock, ROP, EOQ, Days of Supply, and Reorder Decision for a SKU."""
    p50 = forecast.p50_values
    p90 = forecast.p90_values
    if not p50:
        raise ValueError(f"Empty forecast provided for SKU {sku.sku_id}")

    avg_weekly = max(1.0, sum(p50) / len(p50))
    lead_time_demand = _integrate_over_lead_time(p50, sku.lead_time_weeks)

    # Combine model residual std with quantile spread (P90 - P50) / 1.2816
    lt_slices = max(1, int(math.ceil(sku.lead_time_weeks)))
    implied_sigmas = [max(0.0, (p90[i] - p50[i]) / 1.2816) for i in range(min(lt_slices, len(p50)))]
    forecast_sigma = max(forecast.residual_std, sum(implied_sigmas) / len(implied_sigmas))

    z = float(norm.ppf(min(0.999, max(0.50, sku.service_level))))
    demand_var_component = sku.lead_time_weeks * (forecast_sigma ** 2)
    lead_time_var_component = (avg_weekly ** 2) * (sku.lead_time_std_weeks ** 2)
    combined_std_lt = math.sqrt(max(0.0, demand_var_component + lead_time_var_component))

    safety_stock = z * combined_std_lt
    reorder_point = lead_time_demand + safety_stock

    # Annualized EOQ = sqrt(2 * D * S / H)
    annual_demand = avg_weekly * 52.0
    holding_cost_per_unit_yr = max(0.01, sku.unit_cost * sku.holding_cost_rate)
    eoq_raw = math.sqrt((2.0 * annual_demand * sku.ordering_cost) / holding_cost_per_unit_yr)
    eoq = max(sku.moq, int(math.ceil(eoq_raw / sku.moq) * sku.moq))

    inv_position = sku.on_hand_units + sku.on_order_units
    daily_demand = avg_weekly / 7.0
    days_of_supply = sku.on_hand_units / max(0.1, daily_demand)

    # Probability of stocking out during lead time given current inventory position
    if combined_std_lt > 1e-6:
        z_current = (inv_position - lead_time_demand) / combined_std_lt
        stockout_risk_pct = float((1.0 - norm.cdf(z_current)) * 100.0)
    else:
        stockout_risk_pct = 100.0 if inv_position < lead_time_demand else 0.0

    reorder_triggered = inv_position <= reorder_point

    if sku.on_hand_units <= lead_time_demand or inv_position <= 0.70 * reorder_point:
        urgency: UrgencyTier = "CRITICAL"
    elif reorder_triggered:
        urgency = "HIGH"
    elif inv_position <= 1.25 * reorder_point:
        urgency = "WATCH"
    else:
        urgency = "HEALTHY"

    if reorder_triggered:
        # Order-up-to target = ROP + EOQ
        target_stock = reorder_point + eoq
        deficit = max(sku.moq, target_stock - inv_position)
        recommended_units = int(math.ceil(deficit / sku.moq) * sku.moq)
        reason = (
            f"Inventory position ({inv_position} units) <= ROP ({reorder_point:.0f} units); "
            f"DoS={days_of_supply:.1f}d, stockout risk={stockout_risk_pct:.1f}%."
        )
    else:
        recommended_units = 0
        reason = f"Stock healthy ({inv_position} units > ROP {reorder_point:.0f} units)."

    return InventoryAssessment(
        sku_id=sku.sku_id,
        store=sku.store,
        dept=sku.dept,
        category=sku.category,
        supplier_name=sku.supplier_name,
        model_used=forecast.model_name,
        on_hand_units=sku.on_hand_units,
        on_order_units=sku.on_order_units,
        inventory_position=inv_position,
        lead_time_weeks=sku.lead_time_weeks,
        service_level=sku.service_level,
        avg_weekly_forecast=round(avg_weekly, 1),
        lead_time_demand=round(lead_time_demand, 1),
        safety_stock=round(safety_stock, 1),
        reorder_point=round(reorder_point, 1),
        eoq=eoq,
        days_of_supply=round(days_of_supply, 1),
        stockout_risk_pct=round(stockout_risk_pct, 2),
        urgency=urgency,
        reorder_triggered=reorder_triggered,
        recommended_order_units=recommended_units,
        estimated_order_cost=round(recommended_units * sku.unit_cost, 2),
        trigger_reason=reason,
    )
