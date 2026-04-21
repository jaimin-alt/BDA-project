import pandas as pd
import os

def main():
    print("============================================================")
    print("  KAGGLE DATA PREPARATION")
    print("============================================================")
    
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    
    print("[1/3] Loading Raw Kaggle Files...")
    try:
        orders = pd.read_csv(os.path.join(data_dir, "olist_orders_dataset.csv"))
        items = pd.read_csv(os.path.join(data_dir, "olist_order_items_dataset.csv"))
        reviews = pd.read_csv(os.path.join(data_dir, "olist_order_reviews_dataset.csv"))
        products = pd.read_csv(os.path.join(data_dir, "olist_products_dataset.csv"))
        customers = pd.read_csv(os.path.join(data_dir, "olist_customers_dataset.csv"))
    except FileNotFoundError as e:
        print(f"Error: Could not find Kaggle files in {data_dir}. Please ensure they are there.")
        return

    print("[2/3] Merging fragmented data into unified pipeline schema...")
    
    # 1. Orders: We need to merge orders with items (to get price/product) and customers (to get state)
    # Join Orders and Items
    merged_orders = pd.merge(orders, items, on="order_id", how="inner")
    
    # Join with Customers to get the customer state
    merged_orders = pd.merge(merged_orders, customers, on="customer_id", how="inner")
    
    # Select and rename columns to match our expected schema exactly
    final_orders = merged_orders[[
        "order_id", 
        "product_id", 
        "order_purchase_timestamp", 
        "order_delivered_customer_date",
        "order_item_id", # Maps to 'quantity' logically in our pipeline stream
        "price", 
        "freight_value", 
        "customer_state"
    ]].copy()
    final_orders.rename(columns={
        "order_delivered_customer_date": "order_delivered_timestamp",
        "order_item_id": "quantity"
    }, inplace=True)
    
    # 2. Reviews: Format to match our schema
    final_reviews = reviews[[
        "review_id", 
        "order_id", 
        "review_score", 
        "review_comment_message", 
        "review_creation_date"
    ]].copy()
    
    # Some reviews might lack a product_id natively. We pull it via joining with items.
    reviews_with_products = pd.merge(final_reviews, items[["order_id", "product_id"]].drop_duplicates(), on="order_id", how="left")
    
    # 3. Products: Match schema exactly
    final_products = products[[
        "product_id", 
        "product_category_name", 
        "product_weight_g", 
        "product_description_lenght", 
        "product_photos_qty"
    ]].copy()
    final_products.rename(columns={
        "product_category_name": "product_category",
        "product_description_lenght": "product_description_length"
    }, inplace=True)
    # Give random price to products for category analysis fallback
    prices = items.groupby("product_id")["price"].mean().reset_index()
    final_products = pd.merge(final_products, prices, on="product_id", how="left")
    final_products.rename(columns={"price": "product_price"}, inplace=True)

    print("[3/3] Saving cleaned files for Pipeline...")
    final_orders.to_csv(os.path.join(data_dir, "olist_orders.csv"), index=False)
    reviews_with_products.to_csv(os.path.join(data_dir, "olist_reviews.csv"), index=False)
    final_products.to_csv(os.path.join(data_dir, "olist_products.csv"), index=False)

    print("✓ COMPLETE! You are now ready to run the streaming pipeline.")

if __name__ == "__main__":
    main()
