import pandas as pd

SALES_FILE = "sales_train_evaluation.csv/sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv/sell_prices.csv"

print("Loading data...")

sales = pd.read_csv(SALES_FILE, nrows=100)
calendar = pd.read_csv(CALENDAR_FILE)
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

#Reshape sales
df = sales.melt(
    id_vars=id_columns,
    value_vars=day_columns,
    var_name="d",
    value_name="units_sold"
)

#Merge calendar
df = df.merge(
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

df["date"] = pd.to_datetime(df["date"])

#Merge prices
df = df.merge(
    prices,
    on=["store_id", "item_id", "wm_yr_wk"],
    how="left"
)

#Remove periods where product was not available
df = df.dropna(subset=["sell_price"]).copy()

#Sort correctly before creating time-series features
df = df.sort_values(
    ["store_id", "item_id", "date"]
).reset_index(drop=True)

#Previous sales values
df["lag_1"] = df.groupby(
    ["store_id", "item_id"]
)["units_sold"].shift(1)

df["lag_7"] = df.groupby(
    ["store_id", "item_id"]
)["units_sold"].shift(7)

df["lag_14"] = df.groupby(
    ["store_id", "item_id"]
)["units_sold"].shift(14)

df["lag_28"] = df.groupby(
    ["store_id", "item_id"]
)["units_sold"].shift(28)

#Rolling averages
df["rolling_mean_7"] = (
    df.groupby(["store_id", "item_id"])["units_sold"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

df["rolling_mean_28"] = (
    df.groupby(["store_id", "item_id"])["units_sold"]
    .transform(lambda x: x.shift(1).rolling(28).mean())
)
df["rolling_std_7"] = (
    df.groupby(["store_id", "item_id"])["units_sold"]
    .transform(lambda x: x.shift(1).rolling(7).std())
)

df["rolling_std_28"] = (
    df.groupby(["store_id", "item_id"])["units_sold"]
    .transform(lambda x: x.shift(1).rolling(28).std())
)

#Calendar features
df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_month"] = df["date"].dt.day
df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

#Price change from previous available week/day
df["price_change"] = (
    df.groupby(["store_id", "item_id"])["sell_price"]
    .pct_change(fill_method=None)
)

print("\nFeature columns:")
print(
    df[
        [
            "date",
            "item_id",
            "units_sold",
            "sell_price",
            "lag_1",
            "lag_7",
            "lag_14",
            "lag_28",
            "rolling_mean_7",
            "rolling_mean_28",
            "price_change",
            "day_of_week"
        ]
    ].tail(30)
)

print("\nShape:")
print(df.shape)

print("\nMissing values in engineered features:")
print(
    df[
        [
            "lag_1",
            "lag_7",
            "lag_14",
            "lag_28",
            "rolling_mean_7",
            "rolling_mean_28"
        ]
    ].isna().sum()
)