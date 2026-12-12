import yfinance as yf
import pandas as pd
import numpy as np

tickers = ["RELIANCE.NS", "TCS.NS"]

data = yf.download(
    tickers,
    period="1y",
    auto_adjust=True
)

# Extract closing prices
prices = data["Close"]

# Calculate daily returns
returns = prices.pct_change().dropna()

# Calculate average daily return
mean_returns = returns.mean()

# Calculate daily volatility
daily_volatility = returns.std()

# Calculate annualized volatility
annual_volatility = daily_volatility * np.sqrt(252)

# Calculate cumulative returns
cumulative_returns = (1 + returns).cumprod()

# Calculate running maximum
running_max = cumulative_returns.cummax()

# Calculate drawdown
drawdown = (cumulative_returns / running_max) - 1

# Maximum drawdown
max_drawdown = drawdown.min()

print("\nAVERAGE DAILY RETURNS")
print(mean_returns)

print("\nANNUALIZED VOLATILITY")
print(annual_volatility)

print("\nMAXIMUM DRAWDOWN")
print(max_drawdown)


correlation = returns["RELIANCE.NS"].corr(
    returns["TCS.NS"]
)

print(correlation)
