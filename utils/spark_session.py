"""
utils/spark_session.py
-----------------------
Creates a remote SparkSession via Databricks Connect.

Databricks Connect replaces the local Spark binaries and proxies all
Spark operations to the attached cluster — no local JVM required.

Requirements
------------
  pip install databricks-connect==<DBR_VERSION>   # match your cluster runtime
  # e.g. for DBR 14.3 LTS:  pip install databricks-connect==14.3.*

Environment variables (loaded from .env via config/databricks_config.py):
  DATABRICKS_HOST      — workspace URL
  DATABRICKS_TOKEN     — personal access token
  DATABRICKS_CLUSTER_ID — cluster to attach to
"""

from databricks.connect import DatabricksSession
from databricks.sdk.core import Config
from pyspark.sql import SparkSession

from config.databricks_config import settings
from utils.logger import logger

_spark: SparkSession | None = None


def get_spark() -> SparkSession:
    """
    Returns a cached remote SparkSession connected to Databricks.

    On first call the session is created and the cluster is started (if
    stopped).  Subsequent calls return the same session object.
    """
    global _spark
    if _spark is not None:
        return _spark

    logger.info(
        f"Initialising Databricks Connect session → cluster: {settings.cluster_id}"
    )

    sdk_config = Config(
        host=settings.workspace_url,
        token=settings.token,
        cluster_id=settings.cluster_id,
    )

    _spark = DatabricksSession.builder.sdkConfig(sdk_config).getOrCreate()

    # Sanity check
    logger.info(f"Spark version: {_spark.version}")
    logger.info(
        f"Connected to: {_spark.conf.get('spark.databricks.clusterUsageTags.clusterName', 'unknown')}"
    )
    return _spark


def stop_spark() -> None:
    """Gracefully closes the Databricks Connect session."""
    global _spark
    if _spark:
        _spark.stop()
        _spark = None
        logger.info("SparkSession closed.")
