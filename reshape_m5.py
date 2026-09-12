import pandas as pd

SALES_FILE = "sales_train_evaluation.csv/sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"

print("Loading sample...")

sales = pd.read_csv(SALES_FILE, nrows=100)
calendar = pd.read_csv(CALENDAR_FILE)

id_columns = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id"
]

day_columns = [col for col in sales.columns if col.startswith("d_")]

long_sales = sales.melt(
    id_vars=id_columns,
    value_vars=day_columns,
    var_name="d",
    value_name="units_sold"
)

# Add actual dates and calendar information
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

print("\nReshaped data:")
print(long_sales.head(20))

print("\nShape:")
print(long_sales.shape)

print("\nDate range:")
print(long_sales["date"].min(), "to", long_sales["date"].max())

print("\nMissing dates:")
print(long_sales["date"].isna().sum())