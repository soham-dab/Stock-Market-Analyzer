import numpy as np
import pandas as pd
import yfinance as yf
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

np.random.seed(42)

num_portfolios = 10000
stock_names = returns.columns.tolist()

mean_returns = returns.mean()
cov_matrix = returns.cov()

results = []

for i in range(num_portfolios):

    # Generate random weights
    random_weights = np.random.random(len(stock_names))
    random_weights /= random_weights.sum()

    # Annual return
    portfolio_return = np.sum(random_weights * mean_returns) * 252

    # Annual volatility
    portfolio_volatility = np.sqrt(
        random_weights.T @ cov_matrix @ random_weights
    ) * np.sqrt(252)

    # Sharpe ratio
    sharpe_ratio = portfolio_return / portfolio_volatility

    results.append({
        "Return": portfolio_return,
        "Volatility": portfolio_volatility,
        "Sharpe": sharpe_ratio,
        **dict(zip(stock_names, random_weights))
    })

results_df = pd.DataFrame(results)




plt.figure(figsize=(10, 6))

plt.scatter(
    results_df["Volatility"] * 100,
    results_df["Return"] * 100,
    c=results_df["Sharpe"],
    cmap="viridis",
    alpha=0.6
)

plt.colorbar(label="Sharpe Ratio")

plt.xlabel("Annualized Volatility (%)")
plt.ylabel("Annualized Return (%)")
plt.title("Portfolio Risk vs Return")

plt.tight_layout()

plt.savefig(
    "portfolio_risk_return.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Portfolio with maximum Sharpe ratio
best_sharpe = results_df.loc[
    results_df["Sharpe"].idxmax()
]

# Portfolio with minimum volatility
min_volatility = results_df.loc[
    results_df["Volatility"].idxmin()
]

# Portfolio with maximum return
max_return = results_df.loc[
    results_df["Return"].idxmax()
]

print("Best Sharpe Portfolio:")
print(best_sharpe)

print("\nMinimum Volatility Portfolio:")
print(min_volatility)

print("\nMaximum Return Portfolio:")
print(max_return)


plt.figure(figsize=(10, 7))

plt.scatter(
    results_df["Volatility"] * 100,
    results_df["Return"] * 100,
    c=results_df["Sharpe"],
    cmap="viridis",
    alpha=0.6,
    s=10
)

plt.colorbar(label="Sharpe Ratio")

# Highlight minimum volatility portfolio
plt.scatter(
    min_volatility["Volatility"] * 100,
    min_volatility["Return"] * 100,
    color="red",
    marker="*",
    s=250,
    label="Minimum Volatility"
)

# Highlight maximum Sharpe portfolio
plt.scatter(
    best_sharpe["Volatility"] * 100,
    best_sharpe["Return"] * 100,
    color="blue",
    marker="*",
    s=250,
    label="Maximum Sharpe"
)

plt.xlabel("Annualized Volatility (%)")
plt.ylabel("Annualized Return (%)")
plt.title("Efficient Frontier - Portfolio Optimization")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "efficient_frontier.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
