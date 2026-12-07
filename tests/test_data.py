"""Tests for Walmart dataset ingestion and synthetic generator."""

from pathlib import Path

import pandas as pd

from src.data.walmart_loader import (
    build_sku_id,
    generate_synthetic_walmart_data,
    load_walmart_dataset,
)


def test_generate_synthetic_walmart_data_structure():
    ds = generate_synthetic_walmart_data(n_weeks=104, seed=7)
    assert ds.source == "synthetic_walmart"
    assert len(ds.sku_master) == 12
    assert len(ds.sales_df) == 12 * 104

    required_cols = {"Date", "Store", "Dept", "sku_id", "Weekly_Sales", "Weekly_Units", "IsHoliday"}
    assert required_cols.issubset(set(ds.sales_df.columns))
    assert (ds.sales_df["Weekly_Units"] > 0).all()
    assert (ds.sales_df["Weekly_Sales"] > 0).all()


def test_load_walmart_kaggle_csv_override(tmp_path: Path):
    dates = pd.date_range("2023-01-06", periods=110, freq="W-FRI")
    rows = []
    for d in dates:
        rows.append(
            {
                "Store": 2,
                "Dept": 92,
                "Date": d.strftime("%Y-%m-%d"),
                "Weekly_Sales": 6400.0,
                "IsHoliday": 1 if d.isocalendar().week == 47 else 0,
            }
        )
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False)

    ds = load_walmart_dataset(raw_dir=tmp_path, max_skus=5, min_weeks=104)
    sku = build_sku_id(2, 92)
    assert ds.source == "kaggle_raw"
    assert sku in ds.sku_master
    assert len(ds.sales_df) == 110
    assert (ds.sales_df["Weekly_Units"] == 1000).all()
