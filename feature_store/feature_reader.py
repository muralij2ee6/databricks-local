"""
feature_store/feature_reader.py
--------------------------------
Read features from the Databricks Feature Store for model training
or batch inference using FeatureLookup.
"""

from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from pyspark.sql import DataFrame, SparkSession
import pandas as pd

from utils.logger import logger


class FeatureReader:
    """
    Retrieves feature data from the Feature Store.

    create_training_set : join a label DataFrame with looked-up features
    get_feature_df      : read the full feature table as a Spark DataFrame
    to_pandas           : convenience wrapper to collect to Pandas
    """

    def __init__(self, spark: SparkSession):
        self.spark = spark
        self._fe = FeatureEngineeringClient()

    # ── Training set ──────────────────────────────────────────────────────────

    def create_training_set(
        self,
        label_df: DataFrame,
        feature_lookups: list[FeatureLookup],
        label_col: str,
        exclude_columns: list[str] | None = None,
    ):
        """
        Join a label DataFrame with features from the Feature Store.

        This is the standard pattern for creating an ML training dataset
        that is tracked in the Feature Store lineage.

        Parameters
        ----------
        label_df         : DataFrame with primary keys + label column
        feature_lookups  : list of FeatureLookup objects (one per feature table)
        label_col        : name of the target/label column
        exclude_columns  : columns to drop from the final training set

        Returns
        -------
        TrainingSet object (call .load_df() to get the Spark DataFrame)

        Example
        -------
        >>> lookups = [
        ...     FeatureLookup(
        ...         table_name="main.fs.customer_features",
        ...         lookup_key="customer_id",
        ...         feature_names=["age_band", "tenure_months"],
        ...     ),
        ...     FeatureLookup(
        ...         table_name="main.fs.transaction_features",
        ...         lookup_key="customer_id",
        ...     ),
        ... ]
        >>> ts = reader.create_training_set(labels_df, lookups, label_col="churn")
        >>> training_df = ts.load_df()
        """
        logger.info(
            f"Creating training set with {len(feature_lookups)} feature lookup(s)."
        )
        training_set = self._fe.create_training_set(
            df=label_df,
            feature_lookups=feature_lookups,
            label=label_col,
            exclude_columns=exclude_columns or [],
        )
        return training_set

    # ── Direct table reads ────────────────────────────────────────────────────

    def get_feature_df(self, table_name: str) -> DataFrame:
        """Read the latest snapshot of a feature table as a Spark DataFrame."""
        logger.info(f"Reading feature table: {table_name}")
        return self.spark.read.table(table_name)

    def to_pandas(self, table_name: str) -> pd.DataFrame:
        """Return a feature table as a Pandas DataFrame (collects to driver)."""
        return self.get_feature_df(table_name).toPandas()

    # ── Point-in-time lookup ──────────────────────────────────────────────────

    def create_pit_training_set(
        self,
        label_df: DataFrame,
        feature_lookups: list[FeatureLookup],
        label_col: str,
        timestamp_lookup_key: str = "event_timestamp",
    ):
        """
        Point-in-time correct training set for time-series feature tables.

        The Feature Store joins each row in label_df with the feature values
        that were valid at `timestamp_lookup_key` — preventing data leakage.
        """
        logger.info("Creating point-in-time training set.")
        # Add the timestamp key to each lookup that supports PIT
        pit_lookups = []
        for lookup in feature_lookups:
            pit_lookups.append(
                FeatureLookup(
                    table_name=lookup.table_name,
                    lookup_key=lookup.lookup_key,
                    feature_names=lookup.feature_names,
                    timestamp_lookup_key=timestamp_lookup_key,
                )
            )

        return self._fe.create_training_set(
            df=label_df,
            feature_lookups=pit_lookups,
            label=label_col,
        )
