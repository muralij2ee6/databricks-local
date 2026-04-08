"""
transformations/feature_transforms.py
--------------------------------------
Pure PySpark transformation functions.
Each function takes a DataFrame and returns a transformed DataFrame.
These run on the remote Databricks cluster via Databricks Connect.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# ── Customer-level features ──────────────────────────────────────────────────

def compute_customer_age_band(df: DataFrame) -> DataFrame:
    """Bucket customer age into labelled bands."""
    return df.withColumn(
        "age_band",
        F.when(F.col("age") < 25, "18-24")
         .when(F.col("age") < 35, "25-34")
         .when(F.col("age") < 50, "35-49")
         .when(F.col("age") < 65, "50-64")
         .otherwise("65+"),
    )


def compute_customer_tenure_months(df: DataFrame) -> DataFrame:
    """Calculate months since account creation."""
    return df.withColumn(
        "tenure_months",
        F.months_between(F.current_date(), F.col("created_at")).cast("int"),
    )


def compute_customer_features(df: DataFrame) -> DataFrame:
    """Compose all customer-level feature transforms."""
    df = compute_customer_age_band(df)
    df = compute_customer_tenure_months(df)
    return df.select(
        "customer_id",
        "age",
        "age_band",
        "tenure_months",
        "country",
        "segment",
        F.current_timestamp().alias("feature_timestamp"),
    )


# ── Transaction-level / aggregated features ──────────────────────────────────

def compute_transaction_aggregates(df: DataFrame) -> DataFrame:
    """
    Aggregate raw transactions to customer-level rolling features.
    Expects columns: customer_id, amount, txn_timestamp, category
    """
    window_30d = Window.partitionBy("customer_id").orderBy(
        F.col("txn_timestamp").cast("long")
    ).rangeBetween(-30 * 86400, 0)          # 30-day rolling window

    window_90d = Window.partitionBy("customer_id").orderBy(
        F.col("txn_timestamp").cast("long")
    ).rangeBetween(-90 * 86400, 0)          # 90-day rolling window

    df = (
        df
        .withColumn("txn_count_30d", F.count("amount").over(window_30d))
        .withColumn("txn_sum_30d",   F.sum("amount").over(window_30d))
        .withColumn("txn_avg_30d",   F.avg("amount").over(window_30d))
        .withColumn("txn_count_90d", F.count("amount").over(window_90d))
        .withColumn("txn_sum_90d",   F.sum("amount").over(window_90d))
    )
    return df


def compute_category_flags(df: DataFrame, top_categories: list[str]) -> DataFrame:
    """One-hot encode top spending categories as boolean flags."""
    for cat in top_categories:
        df = df.withColumn(
            f"has_{cat.lower()}_txn",
            F.col("category") == cat,
        )
    return df


def build_transaction_features(df: DataFrame) -> DataFrame:
    """
    Full transaction feature pipeline:
    raw transactions → customer-level aggregated feature row.
    """
    TOP_CATEGORIES = ["GROCERY", "TRAVEL", "DINING", "ENTERTAINMENT"]

    df = compute_transaction_aggregates(df)
    df = compute_category_flags(df, TOP_CATEGORIES)

    # Keep only the latest row per customer (most recent transaction)
    w = Window.partitionBy("customer_id").orderBy(F.col("txn_timestamp").desc())
    df = (
        df
        .withColumn("_rn", F.row_number().over(w))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
        .select(
            "customer_id",
            "txn_count_30d",
            "txn_sum_30d",
            "txn_avg_30d",
            "txn_count_90d",
            "txn_sum_90d",
            *[f"has_{c.lower()}_txn" for c in TOP_CATEGORIES],
            F.current_timestamp().alias("feature_timestamp"),
        )
    )
    return df
