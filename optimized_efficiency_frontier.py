
from scipy.optimize import minimize
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf


# ==========================================
# 1. DOWNLOAD STOCK DATA
# ==========================================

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


# ==========================================
# 2. CALCULATE ANNUALIZED RETURN AND COVARIANCE
# ==========================================

mean_returns = returns.mean() * 252
cov_matrix = returns.cov() * 252

stock_names = mean_returns.index
num_assets = len(stock_names)

# Convert to NumPy arrays for matrix calculations
mean_returns = mean_returns.to_numpy()
cov_matrix = cov_matrix.to_numpy()


# ==========================================
# 3. DEFINE PORTFOLIO FUNCTIONS
# ==========================================

def portfolio_return(weights):
    return np.dot(weights, mean_returns)


def portfolio_variance(weights):
    return weights.T @ cov_matrix @ weights


def portfolio_volatility(weights):
    return np.sqrt(portfolio_variance(weights))


def negative_sharpe(weights):
    ret = portfolio_return(weights)
    vol = portfolio_volatility(weights)

    if vol <= 0:
        return 1e10

    return -(ret / vol)


# ==========================================
# 4. DEFINE COMMON OPTIMIZATION SETTINGS
# ==========================================

initial_weights = np.ones(num_assets) / num_assets

# All weights must add up to 1
constraints = [
    {"type": "eq", "fun": lambda w: np.sum(w) - 1}
]

# No short selling: each weight between 0 and 1
bounds = tuple((0, 1) for _ in range(num_assets))


# ==========================================
# 5. MINIMUM VARIANCE PORTFOLIO
# ==========================================

min_result = minimize(
    portfolio_variance,
    initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

if not min_result.success:
    raise RuntimeError(min_result.message)

min_weights = min_result.x

print("\nMINIMUM VARIANCE PORTFOLIO")

for stock, weight in zip(stock_names, min_weights):
    print(stock, round(weight * 100, 2), "%")

print("Annual Return:",
      round(portfolio_return(min_weights) * 100, 2), "%")

print("Annual Volatility:",
      round(portfolio_volatility(min_weights) * 100, 2), "%")


# ==========================================
# 6. MAXIMUM SHARPE PORTFOLIO
# ==========================================

sharpe_result = minimize(
    negative_sharpe,
    initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

if not sharpe_result.success:
    raise RuntimeError(sharpe_result.message)

optimal_weights = sharpe_result.x

print("\nMAXIMUM SHARPE PORTFOLIO")

for stock, weight in zip(stock_names, optimal_weights):
    print(stock, round(weight * 100, 2), "%")

print("Annual Return:",
      round(portfolio_return(optimal_weights) * 100, 2), "%")

print("Annual Volatility:",
      round(portfolio_volatility(optimal_weights) * 100, 2), "%")

print("Sharpe Ratio:",
      round(-sharpe_result.fun, 4))


# ==========================================
# 7. GENERATE EFFICIENT FRONTIER
# ==========================================

target_returns = np.linspace(
    mean_returns.min(),
    mean_returns.max(),
    100
)

frontier_returns = []
frontier_volatility = []

for target in target_returns:

    # Add the target-return constraint
    target_constraints = constraints + [
        {
            "type": "eq",
            "fun": lambda w, target=target:
                portfolio_return(w) - target
        }
    ]

    result = minimize(
        portfolio_variance,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=target_constraints
    )

    if result.success:
        frontier_returns.append(portfolio_return(result.x))
        frontier_volatility.append(portfolio_volatility(result.x))


# ==========================================
# 8. PLOT EFFICIENT FRONTIER
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    np.array(frontier_volatility) * 100,
    np.array(frontier_returns) * 100,
    marker=".",
    label="Efficient Frontier"
)

# Highlight minimum variance portfolio
plt.scatter(
    portfolio_volatility(min_weights) * 100,
    portfolio_return(min_weights) * 100,
    marker="*",
    s=200,
    label="Minimum Variance"
)

# Highlight maximum Sharpe portfolio
plt.scatter(
    portfolio_volatility(optimal_weights) * 100,
    portfolio_return(optimal_weights) * 100,
    marker="*",
    s=200,
    label="Maximum Sharpe"
)

plt.xlabel("Annualized Volatility (%)")
plt.ylabel("Annualized Return (%)")
plt.title("Efficient Frontier")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "optimized_efficient_frontier.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nEfficient Frontier plot saved successfully.")
