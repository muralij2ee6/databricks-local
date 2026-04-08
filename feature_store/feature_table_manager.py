"""
feature_store/feature_table_manager.py
---------------------------------------
Create, describe, and manage Databricks Feature Store tables.

Uses the new `databricks.feature_engineering` client (UC-enabled).
For legacy Hive metastore, swap FeatureEngineeringClient → FeatureStoreClient
from `databricks.feature_store`.
"""

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.sdk import WorkspaceClient
from pyspark.sql import DataFrame

from config.databricks_config import settings
from utils.logger import logger


class FeatureTableManager:
    """
    Handles lifecycle management of Databricks Feature Store tables:
      - create_or_update   : idempotently create or overwrite a feature table
      - describe           : fetch metadata for a feature table
      - delete             : drop a feature table and its backing Delta table
    """

    def __init__(self):
        self._fe = FeatureEngineeringClient()
        self._ws = WorkspaceClient(
            host=settings.workspace_url,
            token=settings.token,
        )

    # ── Create / Update ──────────────────────────────────────────────────────

    def create_or_update(
        self,
        name: str,
        df: DataFrame,
        primary_keys: list[str],
        timestamp_keys: list[str] | None = None,
        description: str = "",
    ) -> None:
        """
        Idempotently create a feature table and write the first batch of data.

        Parameters
        ----------
        name          : fully-qualified table name, e.g. "main.fs.customer_features"
        df            : Spark DataFrame containing the features
        primary_keys  : columns that uniquely identify a row (lookup keys)
        timestamp_keys: optional point-in-time columns
        description   : human-readable description stored as table metadata
        """
        try:
            # If the table already exists, just write new data
            self._fe.get_table(name=name)
            logger.info(f"Feature table '{name}' already exists — merging data.")
            self._fe.write_table(name=name, df=df, mode="merge")
        except Exception:
            # Table does not exist — create it
            logger.info(f"Creating feature table: {name}")
            self._fe.create_table(
                name=name,
                primary_keys=primary_keys,
                timestamp_keys=timestamp_keys or [],
                df=df,
                description=description,
            )
            logger.info(f"Feature table '{name}' created successfully.")

    # ── Read metadata ─────────────────────────────────────────────────────────

    def describe(self, name: str) -> dict:
        """Return feature table metadata as a plain dict."""
        table = self._fe.get_table(name=name)
        info = {
            "name": table.name,
            "catalog": getattr(table, "catalog", None),
            "schema": getattr(table, "database", None),
            "primary_keys": table.primary_keys,
            "features": [f.name for f in (table.features or [])],
        }
        logger.info(f"Feature table metadata: {info}")
        return info

    # ── Delete ────────────────────────────────────────────────────────────────

    def delete(self, name: str) -> None:
        """
        Drop the feature table registration.
        The underlying Delta table is NOT deleted automatically — drop it
        separately via Spark SQL if required.
        """
        self._fe.drop_table(name=name)
        logger.info(f"Feature table '{name}' dropped.")
