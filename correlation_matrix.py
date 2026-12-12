import yfinance as yf
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

tickers = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS"
]

data = yf.download(
    tickers,
    period="1y",
    auto_adjust=True
)

prices = data["Close"]
returns = prices.pct_change().dropna()

correlation_matrix = returns.corr()

print(correlation_matrix)

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.title("Stock Correlation Matrix")
plt.xticks(rotation=45, ha="center")
plt.yticks(rotation=0)

plt.savefig(
    "correlation_matrix.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()