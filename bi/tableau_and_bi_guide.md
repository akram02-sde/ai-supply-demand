# Power BI & Tableau Integration Guide

The FastAPI service exposes flat, analytics-ready endpoints designed for **Power BI** and **Tableau** without requiring intermediate ETL scripts.

## 1. BI Export Endpoints

| Dataset | CSV Endpoint | JSON Endpoint | Key Columns |
| --- | --- | --- | --- |
| **Inventory & Policy KPIs** | `GET /api/v1/bi/export/inventory` | `?format=json` | `sku_id`, `store`, `dept`, `category`, `on_hand_units`, `on_order_units`, `reorder_point`, `safety_stock`, `eoq`, `days_of_supply`, `stockout_risk_pct`, `urgency`, `recommended_order_units` |
| **Multi-Horizon Forecasts** | `GET /api/v1/bi/export/forecasts?horizon_weeks=12` | `?format=json` | `sku_id`, `store`, `dept`, `model_name`, `forecast_date`, `p10_units`, `p50_units`, `p90_units`, `predicted_revenue_usd`, `is_holiday` |
| **Auto-Reorder PO Log** | `GET /api/v1/bi/export/reorders` | `?format=json` | `po_id`, `created_at`, `sku_id`, `supplier_name`, `order_units`, `estimated_cost`, `expected_delivery_weeks`, `urgency`, `status` |

## 2. Connecting Power BI Desktop

1. Start the FastAPI server (`python -m src.cli serve`).
2. Open **Power BI Desktop** -> **Get Data** -> **Web**.
3. Enter `http://127.0.0.1:8000/api/v1/bi/export/inventory` (repeat for `forecasts` and `reorders`), or paste `bi/powerbi_power_query.m` in **Advanced Editor**.
4. Relate the three tables on `sku_id` (`Inventory` 1-to-* `Forecasts`, `Inventory` 1-to-* `Reorders`).
5. Recommended visuals:
   - **Stockout Risk Matrix**: `sku_id` vs. `days_of_supply` colored by `urgency`.
   - **Demand Fan Chart**: `forecast_date` on X-axis, `p10_units`, `p50_units`, `p90_units` on Y-axis.
   - **Automated Spend Tracker**: `estimated_cost` by `supplier_name` and `status`.

## 3. Connecting Tableau Desktop / Public

1. Download the CSV snapshots directly from the dashboard buttons (`Power BI / Tableau CSV`) or via `curl`:
   ```bash
   curl -o walmart_inventory.csv http://127.0.0.1:8000/api/v1/bi/export/inventory
   curl -o walmart_forecasts.csv "http://127.0.0.1:8000/api/v1/bi/export/forecasts?horizon_weeks=12"
   curl -o walmart_reorders.csv http://127.0.0.1:8000/api/v1/bi/export/reorders
   ```
2. In Tableau, choose **Connect -> Text File**, load the three CSVs, and join on `sku_id`.
