"""Data ingestion and synthetic Walmart-schema dataset generation."""

from .walmart_loader import (
    SkuMetadata,
    WalmartDataset,
    build_sku_id,
    generate_synthetic_walmart_data,
    load_walmart_dataset,
)

__all__ = [
    "SkuMetadata",
    "WalmartDataset",
    "build_sku_id",
    "generate_synthetic_walmart_data",
    "load_walmart_dataset",
]
