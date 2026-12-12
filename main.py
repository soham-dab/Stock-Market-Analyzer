import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Download historical stock data
ticker = "RELIANCE.NS"

stock = yf.Ticker(ticker)


data = stock.history(period="1y", interval="1d", auto_adjust=True)



# 2. Display the data
print(data.head())

print("\nTotal observations:", len(data))
print("\nAvailable columns:")
print(data.columns)


# Calculate daily percentage returns
data["Daily_Return"] = data["Close"].pct_change()

print(data[["Close", "Daily_Return"]].head(10))



returns = data["Daily_Return"].dropna()

# Average daily return
average_return = returns.mean()

# Standard deviation of daily returns
daily_volatility = returns.std()

# Annualized volatility
annual_volatility = daily_volatility * np.sqrt(252)

# Best and worst daily returns
best_day = returns.max()
worst_day = returns.min()

print("\n--- STOCK ANALYSIS ---")

print("Average Daily Return:", average_return)
print("Daily Volatility:", daily_volatility)
print("Annualized Volatility:", annual_volatility)
print("Best Daily Return:", best_day)
print("Worst Daily Return:", worst_day)




plt.figure(figsize=(20, 5))

plt.plot(data.index, data["Close"])

plt.title("Reliance Industries - Historical Stock Price")
plt.xlabel("Date")
plt.ylabel("Adjusted Price (INR)")

plt.grid(True)
plt.tight_layout()
plt.savefig("stock_price.png")
plt.close()




plt.figure(figsize=(12, 5))

plt.plot(data.index, data["Daily_Return"])

plt.title("Daily Stock Returns")
plt.xlabel("Date")
plt.ylabel("Daily Return")

plt.grid(True)
plt.tight_layout()
plt.savefig("daily_returns.png")
plt.close()
