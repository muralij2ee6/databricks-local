"""
quickstart_demo.py
------------------
Self-contained demo that runs entirely on your connected Databricks cluster.
It creates synthetic DataFrames in memory (no Delta tables required),
applies all feature transforms, and previews the results.

Run with:
    python quickstart_demo.py
"""

from datetime import datetime, timedelta
import random

from utils.spark_session import get_spark, stop_spark
from utils.logger import logger
from transformations.feature_transforms import (
    compute_customer_features,
    build_transaction_features,
)


def make_customers(spark, n: int = 20):
    """Generate a synthetic customer DataFrame."""
    from pyspark.sql.types import (
        StructType, StructField, StringType, IntegerType, TimestampType
    )

    schema = StructType([
        StructField("customer_id", StringType()),
        StructField("age", IntegerType()),
        StructField("country", StringType()),
        StructField("segment", StringType()),
        StructField("created_at", TimestampType()),
    ])

    countries = ["US", "UK", "DE", "FR", "CA"]
    segments  = ["premium", "standard", "basic"]
    base_date = datetime(2020, 1, 1)

    rows = [
        (
            f"CUST_{i:04d}",
            random.randint(20, 70),
            random.choice(countries),
            random.choice(segments),
            base_date + timedelta(days=random.randint(0, 1500)),
        )
        for i in range(n)
    ]
    return spark.createDataFrame(rows, schema=schema)


def make_transactions(spark, n: int = 200):
    """Generate a synthetic transactions DataFrame."""
    from pyspark.sql.types import (
        StructType, StructField, StringType, DoubleType, TimestampType
    )

    schema = StructType([
        StructField("customer_id", StringType()),
        StructField("amount", DoubleType()),
        StructField("txn_timestamp", TimestampType()),
        StructField("category", StringType()),
    ])

    categories = ["GROCERY", "TRAVEL", "DINING", "ENTERTAINMENT", "RETAIL"]
    base = datetime.now()

    rows = [
        (
            f"CUST_{random.randint(0, 19):04d}",
            round(random.uniform(5.0, 500.0), 2),
            base - timedelta(days=random.randint(0, 120)),
            random.choice(categories),
        )
        for _ in range(n)
    ]
    return spark.createDataFrame(rows, schema=schema)


def main():
    spark = get_spark()

    try:
        # ── Customer features ────────────────────────────────────────────────
        logger.info("Generating synthetic customer data …")
        raw_customers = make_customers(spark, n=20)

        logger.info("Applying customer feature transforms …")
        customer_features = compute_customer_features(raw_customers)

        logger.info("Customer features (sample):")
        customer_features.show(5, truncate=False)
        logger.info(f"Schema: {customer_features.schema.simpleString()}")

        # ── Transaction features ─────────────────────────────────────────────
        logger.info("Generating synthetic transaction data …")
        raw_transactions = make_transactions(spark, n=200)

        logger.info("Applying transaction feature transforms …")
        txn_features = build_transaction_features(raw_transactions)

        logger.info("Transaction features (sample):")
        txn_features.show(5, truncate=False)
        logger.info(f"Schema: {txn_features.schema.simpleString()}")

        # ── Summary ──────────────────────────────────────────────────────────
        logger.info("=" * 55)
        logger.info(f"Customer feature rows : {customer_features.count():,}")
        logger.info(f"Transaction feature rows: {txn_features.count():,}")
        logger.info("Demo complete ✓  — no data was written to the Feature Store.")
        logger.info("=" * 55)
        logger.info(
            "Next step: run  python main.py --pipeline batch  "
            "to write these features to your Databricks Feature Store."
        )

    finally:
        stop_spark()


if __name__ == "__main__":
    main()
