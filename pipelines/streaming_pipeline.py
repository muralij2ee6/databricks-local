"""
pipelines/streaming_pipeline.py
---------------------------------
Streaming feature engineering using Spark Structured Streaming
via Databricks Connect.

Reads from a Delta table (or Kafka) in micro-batch mode and merges
computed features into the Feature Store continuously.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from config.databricks_config import settings
from feature_store.feature_writer import FeatureWriter
from utils.logger import logger


class StreamingFeaturePipeline:
    """
    Continuously computes and writes features from a streaming source.
    """

    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.writer = FeatureWriter(spark)

    def _process_micro_batch(self, batch_df, batch_id: int) -> None:
        """
        Called for each micro-batch.
        Applies transforms and writes to the feature store.
        """
        from transformations.feature_transforms import build_transaction_features

        logger.info(f"Processing micro-batch {batch_id} …")
        feature_df = build_transaction_features(batch_df)
        self.writer.write_batch(
            table_name=settings.feature_table_transactions,
            df=feature_df,
            mode="merge",
        )

    def run(
        self,
        source_table: str,
        checkpoint_location: str,
        trigger_interval: str = "60 seconds",
    ) -> None:
        """
        Start the streaming pipeline.

        Parameters
        ----------
        source_table       : Delta table to stream from (Unity Catalog path)
        checkpoint_location: DBFS or UC Volume path for streaming checkpoint
        trigger_interval   : how often to trigger a micro-batch
        """
        logger.info(f"Starting streaming pipeline from '{source_table}'")

        stream = (
            self.spark.readStream
            .format("delta")
            .table(source_table)
        )

        query = (
            stream.writeStream
            .foreachBatch(self._process_micro_batch)
            .option("checkpointLocation", checkpoint_location)
            .trigger(processingTime=trigger_interval)
            .start()
        )

        logger.info("Streaming query started. Awaiting termination …")
        query.awaitTermination()
