"""
pipelines/batch_pipeline.py
----------------------------
Orchestrates a full batch feature engineering run:

  1. Read raw data from Delta / UC tables
  2. Apply PySpark transformations (runs on the remote cluster)
  3. Write computed features to the Feature Store via BatchConfig

Run this file directly:
    python -m pipelines.batch_pipeline
"""

from pyspark.sql import SparkSession
from databricks.feature_engineering import FeatureEngineeringClient

from config.databricks_config import settings
from feature_store.feature_table_manager import FeatureTableManager
from feature_store.feature_writer import FeatureWriter
from transformations.feature_transforms import (
    compute_customer_features,
    build_transaction_features,
)
from utils.logger import logger


class BatchFeaturePipeline:
    """
    End-to-end batch feature engineering pipeline.

    Parameters
    ----------
    spark : SparkSession connected via Databricks Connect
    """

    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.manager = FeatureTableManager()
        self.writer = FeatureWriter(spark)

    # ── Step 1: read raw data ─────────────────────────────────────────────────

    def _read_raw_customers(self):
        """
        Read raw customer records from a Unity Catalog table.
        Replace the table name with your actual source.
        """
        table = f"{settings.catalog}.raw.customers"
        logger.info(f"Reading raw customers from: {table}")
        return self.spark.read.table(table)

    def _read_raw_transactions(self):
        """
        Read raw transaction records.
        In practice you might also apply date filters here.
        """
        table = f"{settings.catalog}.raw.transactions"
        logger.info(f"Reading raw transactions from: {table}")
        return self.spark.read.table(table)

    # ── Step 2: transform ─────────────────────────────────────────────────────

    def _build_customer_features(self):
        raw = self._read_raw_customers()
        return compute_customer_features(raw)

    def _build_transaction_features(self):
        raw = self._read_raw_transactions()
        return build_transaction_features(raw)

    # ── Step 3: write to feature store ────────────────────────────────────────

    def _write_customer_features(self, df):
        self.manager.create_or_update(
            name=settings.feature_table_customers,
            df=df,
            primary_keys=["customer_id"],
            timestamp_keys=["feature_timestamp"],
            description="Customer demographic and tenure features — refreshed daily.",
        )

    def _write_transaction_features(self, df):
        self.manager.create_or_update(
            name=settings.feature_table_transactions,
            df=df,
            primary_keys=["customer_id"],
            timestamp_keys=["feature_timestamp"],
            description="Customer rolling transaction aggregates — 30d and 90d windows.",
        )

    # ── Step 4: BatchConfig write (alternative to direct write) ──────────────

    def run_batch_config_pipeline(
        self,
        feature_function_name: str,
        input_table_name: str,
        target_feature_table: str,
    ) -> None:
        """
        Use BatchConfig to compute and write features via a registered
        Unity Catalog function.

        This approach is preferred when you want:
          • lineage tracked in Unity Catalog
          • governed scheduling via Databricks Workflows
          • the computation logic versioned as a UC function

        Parameters
        ----------
        feature_function_name : UC function, e.g. "main.fs.compute_cust_features"
        input_table_name      : source Delta table the function reads
        target_feature_table  : destination feature table (fully qualified)
        """
        logger.info("Starting BatchConfig pipeline.")
        self.writer.write_with_batch_config(
            table_name=target_feature_table,
            feature_function_name=feature_function_name,
            input_table_name=input_table_name,
            batch_config_overrides={
                "timestamp_column": "feature_timestamp",
                "output_mode": "merge",
            },
        )
        logger.info("BatchConfig pipeline complete.")

    # ── Main orchestration ────────────────────────────────────────────────────

    def run(self) -> None:
        """Execute the full batch feature engineering pipeline."""
        logger.info("═" * 60)
        logger.info("  BATCH FEATURE ENGINEERING PIPELINE — START")
        logger.info("═" * 60)

        # Customer features
        logger.info("▶ Computing customer features …")
        customer_df = self._build_customer_features()
        customer_df.cache()
        logger.info(f"  Rows: {customer_df.count():,}")
        self._write_customer_features(customer_df)

        # Transaction features
        logger.info("▶ Computing transaction features …")
        txn_df = self._build_transaction_features()
        txn_df.cache()
        logger.info(f"  Rows: {txn_df.count():,}")
        self._write_transaction_features(txn_df)

        logger.info("═" * 60)
        logger.info("  PIPELINE COMPLETE ✓")
        logger.info("═" * 60)


# ── Direct execution ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    from utils.spark_session import get_spark, stop_spark

    spark = get_spark()
    try:
        pipeline = BatchFeaturePipeline(spark)
        pipeline.run()
    finally:
        stop_spark()
