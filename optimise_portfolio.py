import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ----- USER SETTINGS -----
tickers = ["SPY", "QQQ", "DIA", "IWM", "AAPL", "MSFT", "AMZN", "NVDA", "TSLA", "META", "GOOG", "INTC", "BTC-USD", "ETH-USD"]
period = "3y"          # how much history to download
interval = "1d"        # daily
risk_free_rate = 0.00  # annualised (e.g., 0.04 for 4%)
short_selling = False  # True allows negative weights

# ----- DOWNLOAD & CLEAN -----
px = yf.download(tickers, period=period, interval=interval)["Close"]
px = px.dropna(how="all")
px = px.fillna(method="ffill")  # keep lines continuous

# ----- RETURNS & STATS -----
rets = px.pct_change().dropna()
mu = rets.mean() * 252                    # expected annual returns
Sigma = rets.cov() * 252                  # annualised covariance
assets = list(mu.index)
n = len(assets)

# ----- HELPERS -----
def portfolio_stats(w):
    w = np.array(w)
    pret = np.dot(w, mu.values)
    pvar = np.dot(w, Sigma.values @ w)
    pvol = np.sqrt(pvar)
    sharpe = (pret - risk_free_rate) / pvol if pvol > 0 else -np.inf
    return pret, pvol, sharpe

# Constraints: weights sum to 1
cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
# Bounds
if short_selling:
    bnds = tuple((-1.0, 1.0) for _ in range(n))
else:
    bnds = tuple((0.0, 1.0) for _ in range(n))

w0 = np.array([1.0/n]*n)

# ----- OPTIMISE: MAX SHARPE -----
def neg_sharpe(w): return -portfolio_stats(w)[2]
res_max_sharpe = minimize(neg_sharpe, w0, method="SLSQP", bounds=bnds, constraints=cons, options={"maxiter": 200})
w_star = res_max_sharpe.x
ret_star, vol_star, sharpe_star = portfolio_stats(w_star)

# ----- EFFICIENT FRONTIER (target return sweep) -----
target_returns = np.linspace(mu.min(), mu.max(), 50)

def min_vol_for_target(tret):
    cons_tv = (
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "eq", "fun": lambda w: np.dot(w, mu.values) - tret},
    )
    res = minimize(lambda w: np.dot(w, Sigma.values @ w), w0, method="SLSQP", bounds=bnds, constraints=cons_tv)
    w = res.x
    pret, pvol, _ = portfolio_stats(w)
    return pret, pvol, w

ef_points = [min_vol_for_target(t) for t in target_returns]
ef_returns = [p[0] for p in ef_points]
ef_vols = [p[1] for p in ef_points]

# ----- RANDOM PORTFOLIOS (for context cloud) -----
rng = np.random.default_rng(42)
rand_w = rng.dirichlet(np.ones(n), size=3000)  # long-only simplex
if short_selling:
    # approximate random weights with mean 0; normalise to sum=1
    R = rng.normal(size=(3000, n))
    R = np.sign(R) * np.abs(R)  # allow neg
    rand_w = R / R.sum(axis=1, keepdims=True)
rand_stats = np.array([portfolio_stats(w)[:2] for w in rand_w])  # (return, vol)
rp_returns, rp_vols = rand_stats[:,0], rand_stats[:,1]

# ----- OUTPUT -----
weights_table = pd.Series(w_star, index=assets).sort_values(ascending=False)
print("\n=== Max Sharpe Portfolio ===")
print(weights_table.to_string(float_format=lambda x: f"{x:6.2%}"))
print(f"\nExpected annual return: {ret_star:6.2%}")
print(f"Annual volatility     : {vol_star:6.2%}")
print(f"Sharpe ratio          : {sharpe_star:6.2f} (rf={risk_free_rate:.2%})")

weights_table.to_csv("optimal_weights.csv")
px.to_csv("prices_clean.csv")
rets.to_csv("returns_daily.csv")

# ----- PLOT: Efficient Frontier -----
plt.figure(figsize=(10, 7))
plt.scatter(rp_vols, rp_returns, alpha=0.25, s=10, label="Random Portfolios")
plt.plot(ef_vols, ef_returns, lw=2, label="Efficient Frontier")
plt.scatter(vol_star, ret_star, marker="*", s=200, label="Max Sharpe", zorder=5)
plt.xlabel("Volatility (σ, annualised)")
plt.ylabel("Expected Return (annualised)")
plt.title("Efficient Frontier & Max Sharpe Portfolio")
plt.legend()
plt.grid(True)
# plt.savefig("efficient_frontier.png", dpi=300)
plt.show()
