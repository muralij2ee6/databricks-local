"""
tests/test_feature_transforms.py
----------------------------------
Unit tests for PySpark feature transformation functions.
Run with:   pytest tests/

These tests use a local SparkSession (no Databricks connection needed).
"""

import pytest
from datetime import datetime, timedelta
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType,
    DoubleType, TimestampType,
)

from transformations.feature_transforms import (
    compute_customer_age_band,
    compute_customer_tenure_months,
    compute_customer_features,
    build_transaction_features,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def spark():
    """Local SparkSession for unit tests (no Databricks Connect needed)."""
    return (
        SparkSession.builder
        .master("local[2]")
        .appName("feature-engineering-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )


@pytest.fixture
def customer_df(spark):
    schema = StructType([
        StructField("customer_id", StringType()),
        StructField("age", IntegerType()),
        StructField("country", StringType()),
        StructField("segment", StringType()),
        StructField("created_at", TimestampType()),
    ])
    rows = [
        ("C001", 22, "US", "basic",    datetime(2022, 1, 1)),
        ("C002", 30, "UK", "standard", datetime(2021, 6, 1)),
        ("C003", 45, "DE", "premium",  datetime(2020, 3, 1)),
        ("C004", 62, "FR", "standard", datetime(2019, 1, 1)),
        ("C005", 75, "CA", "premium",  datetime(2018, 5, 1)),
    ]
    return spark.createDataFrame(rows, schema=schema)


@pytest.fixture
def transaction_df(spark):
    schema = StructType([
        StructField("customer_id", StringType()),
        StructField("amount", DoubleType()),
        StructField("txn_timestamp", TimestampType()),
        StructField("category", StringType()),
    ])
    base = datetime.now()
    rows = [
        ("C001", 50.0,  base - timedelta(days=5),  "GROCERY"),
        ("C001", 120.0, base - timedelta(days=10), "TRAVEL"),
        ("C001", 30.0,  base - timedelta(days=80), "DINING"),
        ("C002", 200.0, base - timedelta(days=3),  "ENTERTAINMENT"),
        ("C002", 75.0,  base - timedelta(days=15), "GROCERY"),
    ]
    return spark.createDataFrame(rows, schema=schema)


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestAgeBand:
    def test_age_band_values(self, customer_df):
        result = compute_customer_age_band(customer_df)
        bands = {
            row["customer_id"]: row["age_band"]
            for row in result.collect()
        }
        assert bands["C001"] == "18-24"
        assert bands["C002"] == "25-34"
        assert bands["C003"] == "35-49"
        assert bands["C004"] == "50-64"
        assert bands["C005"] == "65+"

    def test_no_null_bands(self, customer_df):
        result = compute_customer_age_band(customer_df)
        nulls = result.filter(result["age_band"].isNull()).count()
        assert nulls == 0


class TestTenureMonths:
    def test_tenure_positive(self, customer_df):
        result = compute_customer_tenure_months(customer_df)
        for row in result.collect():
            assert row["tenure_months"] > 0, (
                f"tenure_months should be positive for {row['customer_id']}"
            )

    def test_older_account_longer_tenure(self, customer_df):
        result = compute_customer_tenure_months(customer_df)
        tenures = {r["customer_id"]: r["tenure_months"] for r in result.collect()}
        # C005 created 2018 should have more tenure than C001 created 2022
        assert tenures["C005"] > tenures["C001"]


class TestCustomerFeatures:
    def test_output_columns(self, customer_df):
        result = compute_customer_features(customer_df)
        expected_cols = {
            "customer_id", "age", "age_band", "tenure_months",
            "country", "segment", "feature_timestamp",
        }
        assert set(result.columns) == expected_cols

    def test_row_count_preserved(self, customer_df):
        result = compute_customer_features(customer_df)
        assert result.count() == customer_df.count()


class TestTransactionFeatures:
    def test_one_row_per_customer(self, transaction_df):
        result = build_transaction_features(transaction_df)
        customer_count = transaction_df.select("customer_id").distinct().count()
        assert result.count() == customer_count

    def test_rolling_counts_non_negative(self, transaction_df):
        result = build_transaction_features(transaction_df)
        for row in result.collect():
            assert row["txn_count_30d"] >= 0
            assert row["txn_count_90d"] >= 0

    def test_90d_count_gte_30d_count(self, transaction_df):
        result = build_transaction_features(transaction_df)
        for row in result.collect():
            assert row["txn_count_90d"] >= row["txn_count_30d"], (
                f"90d count should be >= 30d count for {row['customer_id']}"
            )

    def test_category_flag_columns_present(self, transaction_df):
        result = build_transaction_features(transaction_df)
        for cat in ["grocery", "travel", "dining", "entertainment"]:
            assert f"has_{cat}_txn" in result.columns

    def test_output_has_feature_timestamp(self, transaction_df):
        result = build_transaction_features(transaction_df)
        assert "feature_timestamp" in result.columns
