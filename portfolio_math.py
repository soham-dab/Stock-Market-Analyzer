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


# Standard deviation of daily returns
volatility = returns.std()

print("Daily Volatility:")
print(volatility)

# Covariance between stock returns
covariance_matrix = returns.cov()

print("Covariance Matrix:")
print(covariance_matrix)


#correlation is on scale of (-1,+1)
# - Correlation helps compare relationships between stocks.
# - Covariance is directly used to calculate portfolio variance.
# corr=cov(X,Y)/(std(X)*std(Y))
# sigma_p^2 = w_1^2*sigma_1^2 + w_2^2*sigma_2^2 + 2w_1w_2*Cov(R_1,R_2)


# Equal weights for all five stocks
weights = pd.Series(
    1 / len(returns.columns),
    index=returns.columns
)

# Portfolio variance
portfolio_variance = weights.T @ covariance_matrix @ weights

# Portfolio volatility
portfolio_volatility = np.sqrt(portfolio_variance)

print("Portfolio Variance:", portfolio_variance)
print("Daily Portfolio Volatility (%):", portfolio_volatility * 100)

# Calculate daily portfolio returns
portfolio_returns = (returns * weights).sum(axis=1)

# Calculate portfolio volatility directly
direct_volatility = portfolio_returns.std()

print("Direct Portfolio Volatility:", direct_volatility)

annual_volatility = portfolio_volatility * np.sqrt(252)

print("Annualized Portfolio Volatility:",
      annual_volatility * 100, "%")



#varying weights

# Average daily return of each stock
mean_returns = returns.mean()

# Equal-weight portfolio's expected daily return
portfolio_return = (weights * mean_returns).sum()

print("Expected Daily Portfolio Return:",
      portfolio_return * 100, "%")
