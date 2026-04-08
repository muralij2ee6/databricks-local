"""
config/databricks_config.py
---------------------------
Central configuration loaded from environment variables / .env file.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class DatabricksConfig(BaseSettings):
    """All settings are read from environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Connection ──────────────────────────────────────────────────────────
    host: str = Field(..., alias="DATABRICKS_HOST")
    token: str = Field(..., alias="DATABRICKS_TOKEN")
    cluster_id: str = Field(..., alias="DATABRICKS_CLUSTER_ID")
    http_path: str = Field("", alias="DATABRICKS_HTTP_PATH")

    # ── Unity Catalog ────────────────────────────────────────────────────────
    catalog: str = Field("main", alias="DATABRICKS_CATALOG")
    schema_name: str = Field("feature_engineering", alias="DATABRICKS_SCHEMA")

    # ── Feature Tables ───────────────────────────────────────────────────────
    feature_table_customers: str = Field(
        "main.feature_engineering.customer_features",
        alias="FEATURE_TABLE_CUSTOMERS",
    )
    feature_table_transactions: str = Field(
        "main.feature_engineering.transaction_features",
        alias="FEATURE_TABLE_TRANSACTIONS",
    )

    # ── Jobs ─────────────────────────────────────────────────────────────────
    job_timeout_seconds: int = Field(3600, alias="DATABRICKS_JOB_TIMEOUT_SECONDS")

    # ── Derived helpers ──────────────────────────────────────────────────────
    @property
    def workspace_url(self) -> str:
        return self.host.rstrip("/")

    @property
    def default_schema_path(self) -> str:
        return f"{self.catalog}.{self.schema_name}"


# Singleton — import this everywhere
settings = DatabricksConfig()
