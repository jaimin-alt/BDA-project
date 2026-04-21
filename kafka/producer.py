"""
===========================================================
  KAFKA PRODUCER - Simulates Real-Time E-Commerce Stream
  
  Reads Olist CSV files and publishes each row as a JSON
  message to Kafka topics. This script uses a "Maximum 
  Throughput" strategy for high-speed big data ingestion.
===========================================================
"""

import json
import time
import csv
import os
import sys
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

# --- Configuration ---
KAFKA_BROKER = os.environ.get("KAFKA_BROKER", "localhost:9092")
# Corrected path to the 'extrcated data' folder
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "extrcated data")

# Kafka Topics
TOPIC_ORDERS = "olist-orders"
TOPIC_REVIEWS = "olist-reviews"
TOPIC_PRODUCTS = "olist-products"


def create_producer(retries=5, delay=5):
    """Create Kafka producer with retry logic."""
    for attempt in range(retries):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BROKER,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8") if k else None,
            )
            print(f"  ✓ Connected to Kafka broker at {KAFKA_BROKER}")
            return producer
        except NoBrokersAvailable:
            print(f"  ⚠ Attempt {attempt+1}/{retries}: Kafka not ready, retrying in {delay}s...")
            time.sleep(delay)
    
    print("  ✗ Failed to connect to Kafka. Is the broker running?")
    sys.exit(1)


def stream_csv_to_topic(producer, csv_file, topic, key_field=None):
    """Read a CSV file and stream each row to a Kafka topic at maximum speed."""
    filepath = os.path.join(DATA_DIR, csv_file)
    
    if not os.path.exists(filepath):
        print(f"  ✗ File not found: {filepath}")
        return 0

    count = 0
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row.get(key_field) if key_field else None
            producer.send(topic, key=key, value=dict(row))
            count += 1
            
            if count % 5000 == 0:
                print(f"    → Streamed {count} records to [{topic}]")
    
    producer.flush()
    return count


def main():
    print("=" * 60)
    print("  KAFKA PRODUCER - High-Speed Big Data Ingestion")
    print("=" * 60)
    print(f"  Broker: {KAFKA_BROKER}")
    print(f"  Data Source: {DATA_DIR}")
    print()

    # Connect to Kafka
    producer = create_producer()

    # --- Stream Products (metadata) ---
    print(f"\n[1/3] Streaming Products → [{TOPIC_PRODUCTS}]")
    n = stream_csv_to_topic(producer, "olist_products.csv", TOPIC_PRODUCTS, key_field="product_id")
    print(f"       ✓ {n} products streamed")

    # --- Stream Orders (time-series) ---
    print(f"\n[2/3] Streaming Orders → [{TOPIC_ORDERS}]")
    n = stream_csv_to_topic(producer, "olist_orders.csv", TOPIC_ORDERS, key_field="order_id")
    print(f"       ✓ {n} orders streamed")

    # --- Stream Reviews ---
    print(f"\n[3/3] Streaming Reviews → [{TOPIC_REVIEWS}]")
    n = stream_csv_to_topic(producer, "olist_reviews.csv", TOPIC_REVIEWS, key_field="product_id")
    print(f"       ✓ {n} reviews streamed")

    producer.close()
    print("\n" + "=" * 60)
    print("  ✓ Big Data ingestion complete! (Max Throughput Mode)")
    print("=" * 60)


if __name__ == "__main__":
    main()
