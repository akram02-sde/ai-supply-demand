"""Walmart Retail Sales dataset loader and realistic synthetic generator.

Supports the Kaggle Walmart Store Sales Forecasting schema:
- train.csv: Store, Dept, Date, Weekly_Sales, IsHoliday
- features.csv (optional): Store, Date, Temperature, Fuel_Price, CPI, Unemployment, IsHoliday
- stores.csv (optional): Store, Type, Size

When Kaggle CSVs are absent from ``data/raw/``, generates a deterministic 3-year (156-week)
multi-store, multi-department Walmart-compatible dataset enriched with SKU master inventory
and supplier parameters for end-to-end demand forecasting and automated replenishment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.config import settings

DEPT_CATALOG: dict[int, tuple[str, float, float, str]] = {
    1: ("Candy & Impulse Snacks", 4.50, 2.40, "Mondelez Supply Co."),
    7: ("Toys & Seasonal Games", 24.00, 13.50, "Hasbro Logistics"),
    13: ("Household Paper & Cleaning", 12.50, 7.10, "Procter Direct"),
    38: ("Dairy & Refrigerated", 5.80, 3.35, "Heartland Creameries"),
    72: ("Consumer Electronics", 89.00, 58.00, "Apex Tech Distribution"),
    90: ("Fresh Produce & Bakery", 4.20, 2.30, "Valley Fresh Farms"),
    92: ("Pantry & Dry Grocery", 6.40, 3.60, "Global Foods Wholesale"),
    95: ("Beverages & Hydration", 7.90, 4.30, "Metro Beverage Bottlers"),
}


@dataclass(frozen=True)
class SkuMetadata:
    """Supply chain master attributes for a Store-Dept SKU."""

    sku_id: str
    store: int
    dept: int
    store_type: str
    store_size: int
    category: str
    supplier_name: str
    unit_price: float
    unit_cost: float
    on_hand_units: int
    on_order_units: int
    lead_time_weeks: float
    lead_time_std_weeks: float
    service_level: float
    ordering_cost: float
    holding_cost_rate: float
    moq: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WalmartDataset:
    """Container holding weekly demand history and SKU master metadata."""

    sales_df: pd.DataFrame
    sku_master: dict[str, SkuMetadata]
    source: Literal["kaggle_raw", "synthetic_walmart"]


def build_sku_id(store: int, dept: int) -> str:
    """Return canonical SKU identifier for a Walmart Store and Department."""
    return f"STR{int(store):02d}-DEPT{int(dept):02d}"


def _walmart_holiday_flags(dates: pd.DatetimeIndex) -> np.ndarray:
    """Identify major US retail holiday weeks (Super Bowl, Labor Day, Thanksgiving, Christmas)."""
    iso_weeks = dates.isocalendar().week.to_numpy()
    return np.isin(iso_weeks, [6, 36, 47, 51, 52]).astype(int)


def generate_synthetic_walmart_data(
    n_weeks: int = 156,
    seed: int = 42,
    end_date: str = "2026-11-27",
) -> WalmartDataset:
    """Generate 3 years of weekly Walmart-schema sales + supply chain master data.

    Includes 12 SKUs across 3 store types (A, B, C) with distinct seasonality,
    holiday surges, price/macro covariates, and diverse initial inventory positions
    (critical stockout risk, below ROP, watch, and healthy).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end_date, periods=n_weeks, freq="W-FRI")
    is_holiday = _walmart_holiday_flags(dates)
    t = np.arange(n_weeks, dtype=float)
    week_of_year = dates.isocalendar().week.to_numpy().astype(float)

    # Shared macro-economic & weather drivers per store
    store_profiles = {
        1: ("A", 151315, 1.25),
        4: ("A", 205863, 1.40),
        14: ("B", 118221, 0.95),
        33: ("C", 39690, 0.65),
    }

    # (store, dept, base_weekly_units, trend_per_yr, holiday_lift, stock_multiplier, on_order, lead_time)
    sku_specs = [
        (1, 92, 1450, 0.06, 0.32, 1.1, 0, 2.0),     # CRITICAL: low stock, fast mover
        (1, 95, 1180, 0.04, 0.25, 2.4, 300, 2.0),   # HIGH/WATCH: moderate stock
        (1, 72, 140, 0.08, 0.85, 1.3, 0, 3.0),      # CRITICAL: long lead time electronics
        (1, 38, 920, 0.03, 0.18, 4.2, 0, 1.0),      # HEALTHY: fresh dairy short lead time
        (4, 92, 1680, 0.05, 0.30, 1.6, 400, 2.0),   # HIGH: high volume pantry
        (4, 7, 260, 0.02, 1.20, 1.2, 0, 3.5),       # CRITICAL: seasonal toys w/ big Q4 spike
        (4, 13, 640, 0.03, 0.15, 3.5, 0, 2.0),      # HEALTHY: household paper
        (4, 95, 1320, 0.05, 0.28, 2.1, 200, 2.0),   # WATCH/HIGH
        (14, 1, 780, 0.01, 0.55, 1.4, 0, 2.0),      # CRITICAL: impulse snacks
        (14, 90, 890, 0.04, 0.22, 2.8, 0, 1.0),     # HEALTHY: produce
        (33, 92, 540, 0.02, 0.26, 1.5, 100, 2.5),   # HIGH: smaller Type C store
        (33, 13, 310, 0.02, 0.14, 4.8, 0, 2.0),     # HEALTHY
    ]

    rows: list[dict] = []
    sku_master: dict[str, SkuMetadata] = {}

    for idx, (store, dept, base_units, trend_yr, holiday_lift, stock_mult, on_order, lt) in enumerate(sku_specs):
        store_type, store_size, _ = store_profiles[store]
        category, unit_price, unit_cost, supplier = DEPT_CATALOG[dept]
        sku_id = build_sku_id(store, dept)

        # Seasonal signal: annual + semi-annual harmonics + Q4 ramp
        phase = (idx % 4) * 0.2
        annual_wave = 0.18 * np.sin(2 * np.pi * week_of_year / 52.0 - 0.6 + phase)
        semi_annual = 0.07 * np.cos(4 * np.pi * week_of_year / 52.0)
        q4_boost = np.where((week_of_year >= 45) & (week_of_year <= 52), 0.22 + 0.35 * (dept == 7), 0.0)
        trend = 1.0 + trend_yr * (t / 52.0)

        # Macro covariates (Walmart features.csv style)
        temperature = 58.0 + 22.0 * np.sin(2 * np.pi * (week_of_year - 15) / 52.0) + rng.normal(0, 3.0, n_weeks)
        fuel_price = 3.25 + 0.35 * np.sin(2 * np.pi * t / 90.0) + rng.normal(0, 0.05, n_weeks)
        cpi = 218.0 + 0.09 * t + rng.normal(0, 0.2, n_weeks)
        unemployment = 6.2 - 0.008 * t + rng.normal(0, 0.08, n_weeks)

        noise = rng.normal(1.0, 0.065, n_weeks)
        demand_multiplier = trend * (1.0 + annual_wave + semi_annual + q4_boost + holiday_lift * is_holiday) * noise
        weekly_units = np.maximum(15, np.round(base_units * demand_multiplier)).astype(int)
        weekly_sales = np.round(weekly_units * unit_price, 2)

        recent_avg_units = float(np.mean(weekly_units[-8:]))
        on_hand = max(10, int(round(recent_avg_units * stock_mult)))

        sku_master[sku_id] = SkuMetadata(
            sku_id=sku_id,
            store=store,
            dept=dept,
            store_type=store_type,
            store_size=store_size,
            category=category,
            supplier_name=supplier,
            unit_price=unit_price,
            unit_cost=unit_cost,
            on_hand_units=on_hand,
            on_order_units=on_order,
            lead_time_weeks=lt,
            lead_time_std_weeks=round(lt * 0.22, 2),
            service_level=0.98 if dept in (38, 90, 92) else 0.95,
            ordering_cost=145.0 if dept == 72 else 95.0,
            holding_cost_rate=0.24 if dept in (38, 90) else 0.20,
            moq=25 if dept == 72 else 50,
        )

        for i in range(n_weeks):
            rows.append(
                {
                    "Date": dates[i],
                    "Store": store,
                    "Dept": dept,
                    "sku_id": sku_id,
                    "Weekly_Sales": float(weekly_sales[i]),
                    "Weekly_Units": int(weekly_units[i]),
                    "IsHoliday": int(is_holiday[i]),
                    "Temperature": round(float(temperature[i]), 2),
                    "Fuel_Price": round(float(fuel_price[i]), 3),
                    "CPI": round(float(cpi[i]), 2),
                    "Unemployment": round(float(unemployment[i]), 2),
                    "Type": store_type,
                    "Size": store_size,
                }
            )

    sales_df = pd.DataFrame(rows).sort_values(["sku_id", "Date"]).reset_index(drop=True)
    return WalmartDataset(sales_df=sales_df, sku_master=sku_master, source="synthetic_walmart")


def load_walmart_dataset(
    raw_dir: Path | None = None,
    max_skus: int = 12,
    min_weeks: int = 104,
) -> WalmartDataset:
    """Load Kaggle Walmart CSVs if present in ``raw_dir``, otherwise generate synthetic data."""
    target_dir = raw_dir or settings.data_raw_dir
    train_path = target_dir / "train.csv"

    if not train_path.exists():
        return generate_synthetic_walmart_data()

    df = pd.read_csv(train_path, parse_dates=["Date"])
    required_cols = {"Store", "Dept", "Date", "Weekly_Sales"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Walmart train.csv missing required columns: {sorted(missing)}")

    if "IsHoliday" not in df.columns:
        df["IsHoliday"] = 0
    df["IsHoliday"] = df["IsHoliday"].astype(int)

    features_path = target_dir / "features.csv"
    if features_path.exists():
        features_df = pd.read_csv(features_path, parse_dates=["Date"])
        merge_cols = [c for c in ["Store", "Date", "Temperature", "Fuel_Price", "CPI", "Unemployment"] if c in features_df.columns]
        df = df.merge(features_df[merge_cols].drop_duplicates(["Store", "Date"]), on=["Store", "Date"], how="left")
    else:
        df["Temperature"] = 60.0
        df["Fuel_Price"] = 3.40
        df["CPI"] = 220.0
        df["Unemployment"] = 6.0

    stores_path = target_dir / "stores.csv"
    if stores_path.exists():
        stores_df = pd.read_csv(stores_path)
        df = df.merge(stores_df[["Store", "Type", "Size"]].drop_duplicates("Store"), on="Store", how="left")
    else:
        df["Type"] = "A"
        df["Size"] = 150000

    df["Weekly_Sales"] = df["Weekly_Sales"].clip(lower=0.0)
    df["sku_id"] = [build_sku_id(s, d) for s, d in zip(df["Store"], df["Dept"], strict=True)]

    # Select top SKUs with sufficient history
    counts = df.groupby("sku_id")["Date"].nunique()
    eligible = counts[counts >= min_weeks].index
    if len(eligible) == 0:
        eligible = counts.index
    top_skus = (
        df[df["sku_id"].isin(eligible)]
        .groupby("sku_id")["Weekly_Sales"]
        .mean()
        .nlargest(max_skus)
        .index.tolist()
    )
    df = df[df["sku_id"].isin(top_skus)].copy()

    # Fill covariate gaps cleanly
    for col, default in [("Temperature", 60.0), ("Fuel_Price", 3.4), ("CPI", 220.0), ("Unemployment", 6.0)]:
        if col not in df.columns:
            df[col] = default
        df[col] = df.groupby("Store")[col].ffill().bfill().fillna(default)

    sku_master: dict[str, SkuMetadata] = {}
    unit_prices: dict[str, float] = {}
    for sku_id, grp in df.groupby("sku_id"):
        store = int(grp["Store"].iloc[0])
        dept = int(grp["Dept"].iloc[0])
        category, price, cost, supplier = DEPT_CATALOG.get(
            dept, (f"Department {dept}", 15.0, 8.5, "Walmart National Supplier")
        )
        unit_prices[sku_id] = price
        avg_units = float(np.maximum(1.0, grp["Weekly_Sales"].tail(8).mean() / price))
        sku_master[sku_id] = SkuMetadata(
            sku_id=sku_id,
            store=store,
            dept=dept,
            store_type=str(grp["Type"].iloc[0]),
            store_size=int(grp["Size"].iloc[0]),
            category=category,
            supplier_name=supplier,
            unit_price=price,
            unit_cost=cost,
            on_hand_units=max(10, int(round(avg_units * 1.8))),
            on_order_units=0,
            lead_time_weeks=settings.default_lead_time_weeks,
            lead_time_std_weeks=settings.default_lead_time_std_weeks,
            service_level=settings.default_service_level,
            ordering_cost=settings.default_ordering_cost,
            holding_cost_rate=settings.default_holding_cost_rate,
            moq=50,
        )

    df["Weekly_Units"] = [
        max(1, int(round(sales / unit_prices[sku])))
        for sales, sku in zip(df["Weekly_Sales"], df["sku_id"], strict=True)
    ]
    df = df.sort_values(["sku_id", "Date"]).reset_index(drop=True)
    return WalmartDataset(sales_df=df, sku_master=sku_master, source="kaggle_raw")
