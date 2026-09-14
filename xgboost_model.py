import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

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
    calendar[
        [
            "d",
            "date",
            "wm_yr_wk",
            "month",
            "year"
        ]
    ],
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

group = df.groupby(["store_id", "item_id"])["units_sold"]

df["lag_1"] = group.shift(1)
df["lag_7"] = group.shift(7)
df["lag_14"] = group.shift(14)
df["lag_28"] = group.shift(28)

df["rolling_mean_7"] = (
    group.transform(lambda x: x.shift(1).rolling(7).mean())
)

df["rolling_mean_28"] = (
    group.transform(lambda x: x.shift(1).rolling(28).mean())
)

df["rolling_std_7"] = (
    group.transform(lambda x: x.shift(1).rolling(7).std())
)

df["rolling_std_28"] = (
    group.transform(lambda x: x.shift(1).rolling(28).std())
)

df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_month"] = df["date"].dt.day
df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

df["price_change"] = (
    df.groupby(["store_id", "item_id"])["sell_price"]
    .pct_change(fill_method=None)
)

features = [
    "sell_price",
    "price_change",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_28",
    "day_of_week",
    "day_of_month",
    "week_of_year",
    "month",
    "year"
]

df = df.dropna(subset=features).copy()

validation_start = df["date"].max() - pd.Timedelta(days=27)

train = df[df["date"] < validation_start].copy()
validation = df[df["date"] >= validation_start].copy()

X_train = train[features]
y_train = train["units_sold"]

X_val = validation[features]
y_val = validation["units_sold"]

model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42
)

print("Training XGBoost model...")

model.fit(X_train, y_train)

predictions = model.predict(X_val)

mae = mean_absolute_error(y_val, predictions)
rmse = mean_squared_error(y_val, predictions) ** 0.5

print("\nValidation period:")
print(validation["date"].min(), "to", validation["date"].max())

print("\nTraining rows:")
print(len(train))

print("\nValidation rows:")
print(len(validation))

print("\nXGBoost MAE:")
print(round(mae, 4))

print("\nXGBoost RMSE:")
print(round(rmse, 4))

print("\nBaseline MAE:")
print(1.4389)

print("\nBaseline RMSE:")
print(3.6198)

print("\nMAE improvement:")
print(round(1.4389 - mae, 4))

print("\nRMSE improvement:")
print(round(3.6198 - rmse, 4))

results = validation[
    [
        "date",
        "item_id",
        "store_id",
        "units_sold"
    ]
].copy()

results["prediction"] = predictions

print("\nExample predictions:")
print(results.head(20))