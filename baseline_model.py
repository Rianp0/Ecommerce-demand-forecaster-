import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

SALES_FILE = "sales_train_evaluation.csv/sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv/sell_prices.csv"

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

df = sales.melt(
    id_vars=id_columns,
    value_vars=day_columns,
    var_name="d",
    value_name="units_sold"
)

df = df.merge(
    calendar[["d", "date", "wm_yr_wk"]],
    on="d",
    how="left"
)

df["date"] = pd.to_datetime(df["date"])

df = df.merge(
    prices,
    on=["store_id", "item_id", "wm_yr_wk"],
    how="left"
)

df = df.dropna(subset=["sell_price"]).copy()

df = df.sort_values(
    ["store_id", "item_id", "date"]
).reset_index(drop=True)

# Baseline prediction:
# predict today's sales using sales from 7 days ago
df["baseline_prediction"] = (
    df.groupby(["store_id", "item_id"])["units_sold"]
    .shift(7)
)

# Use the final 28 days as validation
validation_start = df["date"].max() - pd.Timedelta(days=27)

train = df[df["date"] < validation_start].copy()
validation = df[df["date"] >= validation_start].copy()

# Rows without a 7-day history cannot be evaluated
validation = validation.dropna(subset=["baseline_prediction"])

y_true = validation["units_sold"]
y_pred = validation["baseline_prediction"]

mae = mean_absolute_error(y_true, y_pred)
rmse = mean_squared_error(y_true, y_pred) ** 0.5

print("Training period:")
print(train["date"].min(), "to", train["date"].max())

print("\nValidation period:")
print(validation["date"].min(), "to", validation["date"].max())

print("\nTraining rows:")
print(len(train))

print("\nValidation rows:")
print(len(validation))

print("\nBaseline MAE:")
print(round(mae, 4))

print("\nBaseline RMSE:")
print(round(rmse, 4))

print("\nExample predictions:")
print(
    validation[
        [
            "date",
            "item_id",
            "units_sold",
            "baseline_prediction"
        ]
    ].head(20)
)