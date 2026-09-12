import pandas as pd


#FILE PATHS


SALES_FILE = "sales_train_evaluation.csv/sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv/sell_prices.csv"



#LOAD DATA


print("Loading data...")

sales = pd.read_csv(SALES_FILE, nrows=100)
calendar = pd.read_csv(CALENDAR_FILE)
prices = pd.read_csv(PRICES_FILE, nrows=1000)



#INSPECT DATA


print("\n--- SALES ---")
print("Shape:", sales.shape)
print(sales.iloc[:, :15].head())

print("\n--- CALENDAR ---")
print("Shape:", calendar.shape)
print(calendar.head())

print("\n--- PRICES ---")
print("Shape:", prices.shape)
print(prices.head())