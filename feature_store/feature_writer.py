"""
feature_store/feature_writer.py
--------------------------------
Write features to the Databricks Feature Store using BatchConfig.

BatchConfig tells the Feature Engineering client *how* to schedule and
execute recurring batch feature computation jobs directly from code —
no manual cluster setup or notebook required.
"""

from databricks.feature_engineering import (
    FeatureEngineeringClient,
    FeatureFunction,
)
from databricks.feature_engineering.entities.feature_store_batch_config import (
    BatchConfig,                     # SDK >= 0.6  (UC-aware)
)
from pyspark.sql import DataFrame, SparkSession

from config.databricks_config import settings
from utils.logger import logger


class FeatureWriter:
    """
    Writes feature DataFrames to the Feature Store.

    Modes
    -----
    write_batch   : one-shot batch write (merge or overwrite)
    write_with_batch_config : scheduled / governed batch write via BatchConfig
    """

    def __init__(self, spark: SparkSession):
        self.spark = spark
        self._fe = FeatureEngineeringClient()

    # ── Simple batch write ────────────────────────────────────────────────────

    def write_batch(
        self,
        table_name: str,
        df: DataFrame,
        mode: str = "merge",         # "merge" | "overwrite"
    ) -> None:
        """
        Write a pre-computed feature DataFrame to a feature table.

        Parameters
        ----------
        table_name : fully-qualified feature table name
        df         : Spark DataFrame (must include primary key columns)
        mode       : 'merge' upserts; 'overwrite' replaces all rows
        """
        logger.info(f"Writing features to '{table_name}' — mode={mode}")
        self._fe.write_table(name=table_name, df=df, mode=mode)
        logger.info("Feature write complete.")

    # ── BatchConfig write ─────────────────────────────────────────────────────

    def write_with_batch_config(
        self,
        table_name: str,
        feature_function_name: str,
        input_table_name: str,
        batch_config_overrides: dict | None = None,
    ) -> None:
        """
        Write features using BatchConfig — the Feature Store governs scheduling,
        data quality, and lineage tracking.

        BatchConfig links a *feature function* (a registered Python UDF or
        a Delta table transformation) to its output feature table and controls
        how it is run.

        Parameters
        ----------
        table_name            : target feature table (fully qualified)
        feature_function_name : registered function in Unity Catalog,
                                e.g. "main.fs.compute_customer_features"
        input_table_name      : source Delta/UC table the function reads from
        batch_config_overrides: optional dict to override BatchConfig fields
        """
        logger.info(
            f"Configuring BatchConfig for '{table_name}' "
            f"using function '{feature_function_name}'"
        )

        # Base BatchConfig — customise these fields to match your schedule
        batch_config = BatchConfig(
            input_table_name=input_table_name,
            feature_function_name=feature_function_name,
            # Optional overrides
            **(batch_config_overrides or {}),
        )

        logger.info(f"BatchConfig: {batch_config}")

        # The Feature Engineering client executes the batch computation
        # and writes results to the registered feature table.
        self._fe.compute_and_write_batch(
            name=table_name,
            batch_config=batch_config,
        )
        logger.info(f"BatchConfig write finished for '{table_name}'.")

    # ── Convenience: build a BatchConfig dict ─────────────────────────────────

    @staticmethod
    def build_batch_config_dict(
        input_table: str,
        feature_function: str,
        timestamp_column: str = "feature_timestamp",
        output_mode: str = "merge",
    ) -> dict:
        """
        Helper that returns a plain dict you can pass to write_with_batch_config
        as `batch_config_overrides`, or log for debugging.
        """
        return {
            "input_table_name": input_table,
            "feature_function_name": feature_function,
            "timestamp_column": timestamp_column,
            "output_mode": output_mode,
        }
