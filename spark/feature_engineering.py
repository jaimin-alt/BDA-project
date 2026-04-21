"""
===========================================================
  PYSPARK FEATURE ENGINEERING
  
  Reads processed data from HDFS, creates time-series features,
  generates text embeddings, and prepares the final feature
  matrix for the LSTM model.
===========================================================
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, avg, count, sum as spark_sum, lag, dayofweek, month, year,
    when, lit, datediff, to_date, collect_list, udf, pandas_udf
)
from pyspark.sql.window import Window
from pyspark.sql.types import FloatType, ArrayType
import os
import sys

# Suppress Windows PySpark warnings
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

# --- Configuration ---
HDFS_BASE = "hdfs://namenode:9000"
LOCAL_MODE = False  # Running strictly inside Docker natively


def create_spark_session():
    """Create Spark session."""
    if LOCAL_MODE:
        spark = SparkSession.builder \
            .appName("OlistFeatureEngineering") \
            .master("local[*]") \
            .getOrCreate()
    else:
        spark = SparkSession.builder \
            .appName("OlistFeatureEngineering") \
            .master("spark://spark-master:7077") \
            .config("spark.hadoop.fs.defaultFS", HDFS_BASE) \
            .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_data(spark, data_dir):
    """Load processed data from HDFS or local Parquet/CSV."""
    print("\n[1/4] Loading data...")

    if LOCAL_MODE:
        print("    → Reading processed Parquet data downloaded from Hadoop HDFS...")
        hdfs_data = os.path.join(data_dir, "processed_hdfs")
        orders = spark.read.parquet(os.path.join(hdfs_data, "orders"))
        reviews = spark.read.parquet(os.path.join(hdfs_data, "reviews"))
        products = spark.read.parquet(os.path.join(hdfs_data, "products"))
    else:
        orders = spark.read.parquet(f"{HDFS_BASE}/data/processed/orders")
        reviews = spark.read.parquet(f"{HDFS_BASE}/data/processed/reviews")
        products = spark.read.parquet(f"{HDFS_BASE}/data/processed/products")

    print(f"      Orders:   {orders.count()} rows")
    print(f"      Reviews:  {reviews.count()} rows")
    print(f"      Products: {products.count()} rows")

    return orders, reviews, products


def create_daily_sales(orders):
    """Aggregate orders to daily sales per product category."""
    print("[2/4] Creating daily sales aggregation...")

    daily = orders \
        .withColumn("order_date", to_date(col("order_purchase_timestamp"))) \
        .groupBy("order_date", "product_id") \
        .agg(
            spark_sum("quantity").alias("daily_qty"),
            avg("price").alias("avg_price"),
            count("*").alias("order_count"),
            spark_sum(col("price") * col("quantity")).alias("daily_revenue")
        ) \
        .orderBy("product_id", "order_date")

    print(f"      ✓ {daily.count()} daily aggregation rows")
    return daily


def add_time_features(daily_sales):
    """Add time-series features: lags, rolling averages, calendar features."""
    print("[3/4] Engineering time-series features...")

    w = Window.partitionBy("product_id").orderBy("order_date")
    w7 = Window.partitionBy("product_id").orderBy("order_date").rowsBetween(-6, 0)
    w14 = Window.partitionBy("product_id").orderBy("order_date").rowsBetween(-13, 0)
    w30 = Window.partitionBy("product_id").orderBy("order_date").rowsBetween(-29, 0)

    features = daily_sales \
        .withColumn("lag_1", lag("daily_qty", 1).over(w)) \
        .withColumn("lag_3", lag("daily_qty", 3).over(w)) \
        .withColumn("lag_7", lag("daily_qty", 7).over(w)) \
        .withColumn("rolling_avg_7d", avg("daily_qty").over(w7)) \
        .withColumn("rolling_avg_14d", avg("daily_qty").over(w14)) \
        .withColumn("rolling_avg_30d", avg("daily_qty").over(w30)) \
        .withColumn("rolling_std_7d", avg("daily_qty").over(w7)) \
        .withColumn("day_of_week", dayofweek("order_date")) \
        .withColumn("month", month("order_date")) \
        .withColumn("year", year("order_date")) \
        .withColumn("is_weekend", when(
            dayofweek("order_date").isin([1, 7]), 1
        ).otherwise(0)) \
        .fillna(0)

    print(f"      ✓ Added lag, rolling average, and calendar features")
    return features


def add_review_features(features_df, reviews, products, spark):
    """Join review sentiment and product metadata."""
    print("[4/4] Adding review & product features...")

    # Aggregate reviews per product per day
    review_agg = reviews \
        .withColumn("review_date", to_date(col("review_creation_date"))) \
        .groupBy("product_id", "review_date") \
        .agg(
            avg("review_score").alias("avg_review_score"),
            count("*").alias("review_count"),
        )

    # Join review aggregates
    final = features_df \
        .join(review_agg,
              (features_df.product_id == review_agg.product_id) &
              (features_df.order_date == review_agg.review_date),
              "left") \
        .drop(review_agg.product_id) \
        .drop(review_agg.review_date)

    # Join product metadata
    final = final \
        .join(products.select("product_id", "product_category", "product_weight_g"),
              on="product_id", how="left") \
        .fillna({"avg_review_score": 3.0, "review_count": 0})

    print(f"      ✓ Final feature matrix: {final.count()} rows, {len(final.columns)} columns")
    return final


def main():
    print("=" * 60)
    print("  PYSPARK FEATURE ENGINEERING")
    print("=" * 60)

    spark = create_spark_session()
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    output_dir = os.path.join(data_dir, "features")

    # Pipeline
    orders, reviews, products = load_data(spark, data_dir)
    daily_sales = create_daily_sales(orders)
    time_features = add_time_features(daily_sales)
    final_features = add_review_features(time_features, reviews, products, spark)

    # Save
    os.makedirs(output_dir, exist_ok=True)
    final_features.toPandas().to_csv(
        os.path.join(output_dir, "final_features.csv"), index=False
    )

    print(f"\n✓ Features saved to: {output_dir}/final_features.csv")
    print("\nSample output:")
    final_features.show(5, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
