"""
===========================================================
  SPARK STRUCTURED STREAMING PROCESSOR
  
  Consumes data from Kafka topics in real-time,
  cleans/validates it, and writes to HDFS as Parquet.
===========================================================
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    from_json, col, to_date, to_timestamp, when,
    avg, count, sum as spark_sum, lit, current_timestamp
)
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    IntegerType, TimestampType
)

# --- Configuration ---
KAFKA_BROKER = "kafka:29092"
HDFS_BASE = "hdfs://namenode:9000"

# --- Schemas ---
ORDERS_SCHEMA = StructType([
    StructField("order_id", StringType(), True),
    StructField("product_id", StringType(), True),
    StructField("order_purchase_timestamp", StringType(), True),
    StructField("order_delivered_timestamp", StringType(), True),
    StructField("quantity", StringType(), True),
    StructField("price", StringType(), True),
    StructField("freight_value", StringType(), True),
    StructField("customer_state", StringType(), True),
])

REVIEWS_SCHEMA = StructType([
    StructField("review_id", StringType(), True),
    StructField("order_id", StringType(), True),
    StructField("product_id", StringType(), True),
    StructField("review_score", StringType(), True),
    StructField("review_comment_message", StringType(), True),
    StructField("review_creation_date", StringType(), True),
])

PRODUCTS_SCHEMA = StructType([
    StructField("product_id", StringType(), True),
    StructField("product_category", StringType(), True),
    StructField("product_weight_g", StringType(), True),
    StructField("product_price", StringType(), True),
    StructField("product_description_length", StringType(), True),
    StructField("product_photos_qty", StringType(), True),
])


def create_spark_session():
    """Create Spark session with Kafka and HDFS support."""
    spark = SparkSession.builder \
        .appName("OlistStreamProcessor") \
        .master("spark://spark-master:7077") \
        .config("spark.jars.packages",
                "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0") \
        .config("spark.hadoop.fs.defaultFS", f"{HDFS_BASE}") \
        .config("spark.sql.streaming.checkpointLocation",
                f"{HDFS_BASE}/checkpoints") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    return spark


def process_orders_stream(spark):
    """Read orders from Kafka, clean, and write to HDFS."""
    print("\n[STREAM] Starting Orders stream processor...")

    # Read from Kafka
    raw_stream = spark.readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", KAFKA_BROKER) \
        .option("subscribe", "olist-orders") \
        .option("startingOffsets", "earliest") \
        .load()

    # Parse JSON and clean
    orders_df = raw_stream \
        .select(from_json(
            col("value").cast("string"), ORDERS_SCHEMA
        ).alias("data")) \
        .select("data.*") \
        .withColumn("order_date", to_date(col("order_purchase_timestamp"))) \
        .withColumn("quantity", col("quantity").cast(IntegerType())) \
        .withColumn("price", col("price").cast(DoubleType())) \
        .withColumn("freight_value", col("freight_value").cast(DoubleType())) \
        .filter(col("quantity") > 0) \
        .filter(col("price") > 0)

    # Write to HDFS as Parquet
    query = orders_df.writeStream \
        .format("parquet") \
        .option("path", f"{HDFS_BASE}/data/processed/orders") \
        .option("checkpointLocation", f"{HDFS_BASE}/checkpoints/orders") \
        .outputMode("append") \
        .trigger(processingTime="10 seconds") \
        .start()

    return query


def process_reviews_stream(spark):
    """Read reviews from Kafka, clean, and write to HDFS."""
    print("[STREAM] Starting Reviews stream processor...")

    raw_stream = spark.readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", KAFKA_BROKER) \
        .option("subscribe", "olist-reviews") \
        .option("startingOffsets", "earliest") \
        .load()

    reviews_df = raw_stream \
        .select(from_json(
            col("value").cast("string"), REVIEWS_SCHEMA
        ).alias("data")) \
        .select("data.*") \
        .withColumn("review_score", col("review_score").cast(IntegerType())) \
        .withColumn("review_date", to_date(col("review_creation_date"))) \
        .filter(col("review_score").isNotNull()) \
        .filter(col("review_comment_message").isNotNull())

    query = reviews_df.writeStream \
        .format("parquet") \
        .option("path", f"{HDFS_BASE}/data/processed/reviews") \
        .option("checkpointLocation", f"{HDFS_BASE}/checkpoints/reviews") \
        .outputMode("append") \
        .trigger(processingTime="10 seconds") \
        .start()

    return query


def process_products_stream(spark):
    """Read products from Kafka, clean, and write to HDFS."""
    print("[STREAM] Starting Products stream processor...")

    raw_stream = spark.readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", KAFKA_BROKER) \
        .option("subscribe", "olist-products") \
        .option("startingOffsets", "earliest") \
        .load()

    products_df = raw_stream \
        .select(from_json(
            col("value").cast("string"), PRODUCTS_SCHEMA
        ).alias("data")) \
        .select("data.*") \
        .withColumn("product_price", col("product_price").cast(DoubleType())) \
        .withColumn("product_weight_g", col("product_weight_g").cast(IntegerType()))

    query = products_df.writeStream \
        .format("parquet") \
        .option("path", f"{HDFS_BASE}/data/processed/products") \
        .option("checkpointLocation", f"{HDFS_BASE}/checkpoints/products") \
        .outputMode("append") \
        .trigger(processingTime="10 seconds") \
        .start()

    return query


def main():
    print("=" * 60)
    print("  SPARK STRUCTURED STREAMING - Olist Processor")
    print("=" * 60)

    spark = create_spark_session()

    # Start all 3 streaming queries
    q_orders = process_orders_stream(spark)
    q_reviews = process_reviews_stream(spark)
    q_products = process_products_stream(spark)

    print("\n✓ All 3 streams are running!")
    print("  - Orders  → HDFS /data/processed/orders")
    print("  - Reviews → HDFS /data/processed/reviews")
    print("  - Products → HDFS /data/processed/products")
    print("\nWaiting for data... (Press Ctrl+C to stop)")

    # Wait for all queries
    try:
        spark.streams.awaitAnyTermination()
    except KeyboardInterrupt:
        print("\n\n✓ Streaming stopped gracefully.")
        q_orders.stop()
        q_reviews.stop()
        q_products.stop()
        spark.stop()


if __name__ == "__main__":
    main()
