"""End-to-end tests for FastAPI endpoints, dashboard, auto-reorder flow, and BI exports."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.service import SupplyPlanningService


def _make_test_client(tmp_path: Path) -> TestClient:
    service = SupplyPlanningService(
        raw_dir=tmp_path / "empty_raw",
        artifacts_dir=tmp_path / "artifacts",
        orders_path=tmp_path / "orders.json",
        auto_bootstrap=True,
    )
    app = create_app(service=service)
    return TestClient(app)


def test_health_and_dashboard_served(tmp_path: Path):
    client = _make_test_client(tmp_path)

    dash = client.get("/")
    assert dash.status_code == 200
    assert "SupplyAI" in dash.text

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "healthy"
    assert body["sku_count"] == 12
    assert body["capabilities"]["scikit_learn"] is True


def test_forecast_reorder_and_bi_exports(tmp_path: Path):
    client = _make_test_client(tmp_path)

    skus_res = client.get("/api/v1/skus")
    assert skus_res.status_code == 200
    assert skus_res.json()["count"] == 12

    fc_res = client.post(
        "/api/v1/forecast",
        json={"sku_id": "STR01-DEPT92", "horizon_weeks": 8, "model_name": "auto"},
    )
    assert fc_res.status_code == 200
    fc_data = fc_res.json()
    assert len(fc_data["forecast"]) == 8
    assert len(fc_data["history"]) > 0

    # Simulate low stock and verify auto-reorder creates PO
    patch_res = client.patch(
        "/api/v1/skus/STR01-DEPT38/inventory",
        json={"on_hand_units": 100, "on_order_units": 0},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["assessment"]["reorder_triggered"] is True

    ro_res = client.post(
        "/api/v1/reorder/evaluate",
        json={"horizon_weeks": 8, "auto_trigger": True},
    )
    assert ro_res.status_code == 200
    ro_data = ro_res.json()
    assert ro_data["new_purchase_orders_created"] >= 1

    first_po_id = ro_data["new_orders"][0]["po_id"]
    upd_res = client.patch(f"/api/v1/reorder/orders/{first_po_id}", json={"status": "DISPATCHED"})
    assert upd_res.status_code == 200
    assert upd_res.json()["order"]["status"] == "DISPATCHED"

    # Power BI / Tableau CSV exports
    for dataset in ("inventory", "forecasts", "reorders"):
        csv_res = client.get(f"/api/v1/bi/export/{dataset}")
        assert csv_res.status_code == 200
        assert "text/csv" in csv_res.headers["content-type"]
        assert "sku_id" in csv_res.text
