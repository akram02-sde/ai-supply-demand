"""Automated Purchase Order (PO) triggering, deduplication, and approval workflow."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from src.config import settings
from src.data.walmart_loader import SkuMetadata
from src.forecasting.base import ForecastResult
from src.supply_chain.inventory import InventoryAssessment, UrgencyTier, assess_sku_inventory

OrderStatus = Literal["PENDING_APPROVAL", "AUTO_APPROVED", "DISPATCHED", "REJECTED"]


@dataclass
class PurchaseOrder:
    """Automated replenishment Purchase Order triggered by the supply planning engine."""

    po_id: str
    created_at: str
    sku_id: str
    store: int
    dept: int
    category: str
    supplier_name: str
    order_units: int
    unit_cost: float
    estimated_cost: float
    expected_delivery_weeks: float
    urgency: UrgencyTier
    status: OrderStatus
    trigger_reason: str
    model_used: str

    def to_dict(self) -> dict:
        return asdict(self)


class AutoReorderEngine:
    """Evaluates SKU inventory against ML forecasts and triggers automatic Purchase Orders."""

    def __init__(
        self,
        orders_path: Path | None = None,
        auto_approve_max_cost: float = 10000.0,
    ):
        self.orders_path = orders_path or (settings.data_processed_dir / "purchase_orders.json")
        self.orders_path.parent.mkdir(parents=True, exist_ok=True)
        self.auto_approve_max_cost = auto_approve_max_cost
        self.orders: list[PurchaseOrder] = self._load_orders()

    def _load_orders(self) -> list[PurchaseOrder]:
        if not self.orders_path.exists():
            return []
        try:
            raw = json.loads(self.orders_path.read_text(encoding="utf-8"))
            return [PurchaseOrder(**item) for item in raw]
        except Exception:
            return []

    def _save_orders(self) -> None:
        self.orders_path.write_text(
            json.dumps([o.to_dict() for o in self.orders], indent=2),
            encoding="utf-8",
        )

    def _has_open_po(self, sku_id: str) -> bool:
        return any(
            o.sku_id == sku_id and o.status in ("PENDING_APPROVAL", "AUTO_APPROVED")
            for o in self.orders
        )

    def evaluate_and_trigger(
        self,
        skus: dict[str, SkuMetadata],
        forecasts: dict[str, ForecastResult],
        auto_trigger: bool = True,
        force_duplicate: bool = False,
    ) -> tuple[list[InventoryAssessment], list[PurchaseOrder]]:
        """Evaluate inventory health across SKUs and emit POs for items at or below ROP."""
        assessments: list[InventoryAssessment] = []
        newly_created: list[PurchaseOrder] = []

        for sku_id, sku in skus.items():
            if sku_id not in forecasts:
                continue
            assessment = assess_sku_inventory(sku, forecasts[sku_id])
            assessments.append(assessment)

            if auto_trigger and assessment.reorder_triggered and assessment.recommended_order_units > 0:
                if not force_duplicate and self._has_open_po(sku_id):
                    continue

                status: OrderStatus = (
                    "AUTO_APPROVED"
                    if assessment.estimated_order_cost <= self.auto_approve_max_cost
                    else "PENDING_APPROVAL"
                )
                po = PurchaseOrder(
                    po_id=f"PO-{datetime.now(UTC).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}",
                    created_at=datetime.now(UTC).isoformat(),
                    sku_id=sku.sku_id,
                    store=sku.store,
                    dept=sku.dept,
                    category=sku.category,
                    supplier_name=sku.supplier_name,
                    order_units=assessment.recommended_order_units,
                    unit_cost=sku.unit_cost,
                    estimated_cost=assessment.estimated_order_cost,
                    expected_delivery_weeks=sku.lead_time_weeks,
                    urgency=assessment.urgency,
                    status=status,
                    trigger_reason=assessment.trigger_reason,
                    model_used=assessment.model_used,
                )
                self.orders.insert(0, po)
                newly_created.append(po)

        if newly_created:
            self._save_orders()

        urgency_rank = {"CRITICAL": 0, "HIGH": 1, "WATCH": 2, "HEALTHY": 3}
        assessments.sort(key=lambda a: (urgency_rank[a.urgency], a.days_of_supply))
        return assessments, newly_created

    def update_order_status(self, po_id: str, new_status: OrderStatus) -> PurchaseOrder:
        """Approve, dispatch, or reject an existing Purchase Order."""
        for order in self.orders:
            if order.po_id == po_id:
                order.status = new_status
                self._save_orders()
                return order
        raise KeyError(f"Purchase order '{po_id}' not found.")

    def clear_orders(self) -> None:
        self.orders.clear()
        self._save_orders()
