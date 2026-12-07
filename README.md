# AI-Driven Demand Forecasting & Automated Supply Planning

An end-to-end Supply Chain ML platform that forecasts weekly SKU demand on the **Walmart Retail Sales** schema, quantifies forecast uncertainty (`P10 / P50 / P90`), computes dynamic **Safety Stock**, **Reorder Points (ROP)**, and **EOQ**, and automatically triggers **Purchase Orders (POs)** through a **FastAPI** service, interactive **Command Center Dashboard**, **Power BI / Tableau** export endpoints, and **GitHub Actions CI/CD**.

## Architecture

```
Walmart Sales Data (Kaggle CSV or Built-in Generator)
        │
        ▼
Feature & Series Pipeline (src/data/walmart_loader.py)
        │
        ├──► Core ML Forecasters (src/forecasting/sklearn_models.py)
        │      • QuantileGBRForecaster (P10/P50/P90)
        │      • HoltWintersForecaster (52w Seasonal)
        │      • RidgeSeasonalForecaster (Fourier + Lags)
        │
        └──► Optional unit8co/darts Adapters (src/forecasting/darts_models.py)
               • Darts ExponentialSmoothing
               • Darts Prophet
               • Darts PyTorch LSTM (RNNModel + QuantileRegression)
        │
        ▼
Backtest Champion Selection (WAPE / RMSE) & Registry (src/forecasting/registry.py)
        │
        ▼
Automated Supply Planning & Reorder Engine (src/supply_chain/)
  • Safety Stock = z * sqrt(L * sigma_d^2 + d_bar^2 * sigma_L^2)
  • ROP = Lead-Time Forecasted Demand + Safety Stock
  • EOQ = sqrt(2 * D * S / H) rounded to Supplier MOQ
  • Auto-PO Generation & Approval Workflow
        │
        ├──► FastAPI REST API + Swagger (/docs)
        ├──► Live Web Dashboard (/)
        └──► Power BI & Tableau CSV/JSON Exports (/api/v1/bi/export/*)
```

## Quickstart

### 1. Create virtual environment & install dependencies

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

*(Optional)* To also enable **unit8co/darts**, **Prophet**, and **PyTorch LSTM** models:

```bash
pip install -r requirements-ml.txt
```

### 2. Optional: Use Kaggle Walmart Retail Sales Dataset

Download `train.csv`, `features.csv`, and `stores.csv` from Kaggle's **Walmart Recruiting - Store Sales Forecasting** competition and place them inside `data/raw/`.  
If `data/raw/train.csv` is not present, the loader automatically generates a realistic 156-week, 12-SKU Walmart-schema dataset with holiday surges and supply chain master parameters.

### 3. Train & Backtest Models

```bash
python -m src.cli train --validation-weeks 12
```

### 4. Run Auto-Reorder Scan

```bash
python -m src.cli reorder
```

### 5. Launch FastAPI & Interactive Dashboard

```bash
python -m src.cli serve --host 127.0.0.1 --port 8000
```

Then open:
- **Interactive Dashboard**: http://127.0.0.1:8000/
- **OpenAPI / Swagger Docs**: http://127.0.0.1:8000/docs

## Key API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status, dataset source, active ML backends |
| `GET` | `/api/v1/skus` | List all SKUs with Safety Stock, ROP, EOQ, DoS, Urgency |
| `GET` | `/api/v1/skus/{sku_id}` | 52-week history + multi-horizon forecast + policy card |
| `PATCH` | `/api/v1/skus/{sku_id}/inventory` | Update on-hand / on-order units for what-if simulation |
| `POST` | `/api/v1/forecast` | Run demand forecast (`auto` or specific model) |
| `GET` | `/api/v1/models/leaderboard` | Backtest WAPE, MAPE, RMSE, MAE per SKU & model |
| `POST` | `/api/v1/models/train` | Retrain models and persist artifacts |
| `POST` | `/api/v1/reorder/evaluate` | Evaluate inventory vs. forecast and auto-trigger POs |
| `GET` | `/api/v1/reorder/orders` | List generated Purchase Orders |
| `PATCH` | `/api/v1/reorder/orders/{po_id}` | Approve, dispatch, or reject a PO |
| `GET` | `/api/v1/bi/export/{dataset}` | Export `inventory`, `forecasts`, or `reorders` as CSV/JSON |

## Power BI & Tableau Integration

See [`bi/tableau_and_bi_guide.md`](bi/tableau_and_bi_guide.md) and [`bi/powerbi_power_query.m`](bi/powerbi_power_query.m) for connecting Power BI Desktop or Tableau directly to the live `/api/v1/bi/export/*` endpoints.

## Running Tests, Linting & Docker

```bash
ruff check src tests
pytest -v
docker compose up --build
```
