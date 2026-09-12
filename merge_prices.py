import pandas as pd

SALES_FILE = "sales_train_evaluation.csv/sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv/sell_prices.csv"

print("Loading data...")

sales = pd.read_csv(SALES_FILE, nrows=100)
calendar = pd.read_csv(CALENDAR_FILE)

# Load full price table for now
prices = pd.read_csv(PRICES_FILE)

id_columns = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id"
]

day_columns = [col for col in sales.columns if col.startswith("d_")]

# Reshape sales
long_sales = sales.melt(
    id_vars=id_columns,
    value_vars=day_columns,
    var_name="d",
    value_name="units_sold"
)

# Add calendar information
long_sales = long_sales.merge(
    calendar[
        [
            "d",
            "date",
            "wm_yr_wk",
            "weekday",
            "month",
            "year"
        ]
    ],
    on="d",
    how="left"
)

long_sales["date"] = pd.to_datetime(long_sales["date"])

# Merge selling prices
merged = long_sales.merge(
    prices,
    on=["store_id", "item_id", "wm_yr_wk"],
    how="left"
)

print("\nMerged sample:")
print(
    merged[
        [
            "date",
            "item_id",
            "store_id",
            "units_sold",
            "sell_price"
        ]
    ].head(30)
)

print("\nShape:")
print(merged.shape)

print("\nMissing prices:")
print(merged["sell_price"].isna().sum())

print("\nPercentage missing:")
print(round(merged["sell_price"].isna().mean() * 100, 2), "%")

missing_price_with_sales = merged[
    (merged["sell_price"].isna()) &
    (merged["units_sold"] > 0)
]

print("\nRows with sales but missing price:")
print(len(missing_price_with_sales))

print("\nExample rows:")
print(
    missing_price_with_sales[
        ["date", "item_id", "store_id", "units_sold", "sell_price"]
    ].head(20)
)

# Remove periods before a product was available for sale
merged = merged.dropna(subset=["sell_price"]).copy()

print("\nAfter removing unavailable product periods:")
print("Shape:", merged.shape)
print("Missing prices:", merged["sell_price"].isna().sum())