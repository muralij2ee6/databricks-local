"""
main.py
-------
Entry point for the Databricks Feature Engineering project.

Usage
-----
    # Run the full batch pipeline
    python main.py

    # Run a specific pipeline
    python main.py --pipeline batch
    python main.py --pipeline streaming
    python main.py --pipeline batch_config
    python main.py --pipeline job --job-id 12345
"""

import argparse
import sys

from config.databricks_config import settings
from utils.spark_session import get_spark, stop_spark
from utils.logger import logger


def run_batch(spark):
    """Run the standard batch feature engineering pipeline."""
    from pipelines.batch_pipeline import BatchFeaturePipeline
    pipeline = BatchFeaturePipeline(spark)
    pipeline.run()


def run_batch_config(spark):
    """
    Run the BatchConfig-governed feature pipeline.
    Requires a registered Unity Catalog feature function.
    Update the function name and table names to match your workspace.
    """
    from pipelines.batch_pipeline import BatchFeaturePipeline
    pipeline = BatchFeaturePipeline(spark)
    pipeline.run_batch_config_pipeline(
        feature_function_name=f"{settings.catalog}.{settings.schema_name}.compute_customer_features",
        input_table_name=f"{settings.catalog}.raw.customers",
        target_feature_table=settings.feature_table_customers,
    )


def run_streaming(spark):
    """Run the Structured Streaming feature pipeline."""
    from pipelines.streaming_pipeline import StreamingFeaturePipeline
    pipeline = StreamingFeaturePipeline(spark)
    pipeline.run(
        source_table=f"{settings.catalog}.raw.transactions_stream",
        checkpoint_location=f"dbfs:/checkpoints/{settings.schema_name}/transactions",
        trigger_interval="60 seconds",
    )


def run_job(job_id: int):
    """Trigger a pre-configured Databricks Job by ID."""
    from jobs.job_submitter import DatabricksJobSubmitter
    submitter = DatabricksJobSubmitter()
    submitter.run_job(job_id=job_id, wait=True)


def describe_feature_tables():
    """Print metadata for the configured feature tables."""
    from feature_store.feature_table_manager import FeatureTableManager
    manager = FeatureTableManager()
    for table in [settings.feature_table_customers, settings.feature_table_transactions]:
        try:
            manager.describe(table)
        except Exception as e:
            logger.warning(f"Could not describe '{table}': {e}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Databricks Feature Engineering — local runner"
    )
    parser.add_argument(
        "--pipeline",
        choices=["batch", "batch_config", "streaming", "job", "describe"],
        default="batch",
        help="Which pipeline to run (default: batch)",
    )
    parser.add_argument(
        "--job-id",
        type=int,
        default=None,
        help="Databricks Job ID (required when --pipeline=job)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    logger.info(f"Workspace : {settings.workspace_url}")
    logger.info(f"Catalog   : {settings.catalog}.{settings.schema_name}")
    logger.info(f"Pipeline  : {args.pipeline}")

    # Pipelines that need a Spark session
    spark_pipelines = {"batch", "batch_config", "streaming"}

    spark = None
    try:
        if args.pipeline in spark_pipelines:
            spark = get_spark()

        if args.pipeline == "batch":
            run_batch(spark)

        elif args.pipeline == "batch_config":
            run_batch_config(spark)

        elif args.pipeline == "streaming":
            run_streaming(spark)

        elif args.pipeline == "job":
            if not args.job_id:
                logger.error("--job-id is required when --pipeline=job")
                sys.exit(1)
            run_job(args.job_id)

        elif args.pipeline == "describe":
            describe_feature_tables()

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except Exception as exc:
        logger.exception(f"Pipeline failed: {exc}")
        sys.exit(1)
    finally:
        if spark:
            stop_spark()


if __name__ == "__main__":
    main()
