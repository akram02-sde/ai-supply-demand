"""Application configuration using Pydantic settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for forecasting, supply planning, and FastAPI."""

    model_config = SettingsConfigDict(env_prefix="SUPPLY_AI_", env_file=".env", extra="ignore")

    project_name: str = "AI-Driven Demand Forecasting & Automated Supply Planning"
    api_version: str = "1.0.0"

    base_dir: Path = Path(__file__).resolve().parent.parent
    data_raw_dir: Path = base_dir / "data" / "raw"
    data_processed_dir: Path = base_dir / "data" / "processed"
    artifacts_dir: Path = base_dir / "models" / "artifacts"

    # Forecasting defaults
    default_horizon_weeks: int = 8
    validation_weeks: int = 12
    default_model_name: str = "auto"

    # Supply chain policy defaults
    default_service_level: float = 0.95
    default_lead_time_weeks: float = 2.0
    default_lead_time_std_weeks: float = 0.4
    default_ordering_cost: float = 120.0
    default_holding_cost_rate: float = 0.22


settings = Settings()
