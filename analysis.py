"""Reproduces the tables and figures in README.md.

Run:  pip install -r requirements.txt
      python analysis.py
Data: vega-datasets 2.8.0 (stocks.csv, sp500.csv), downloaded on first run.
"""
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm

BASE = "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/"
STOCKS = ["MSFT", "IBM", "AAPL", "AMZN"]
RATE, T, S0 = 0.03, 0.25, 100.0


def load(name):
    if not os.path.exists(name):
        urllib.request.urlretrieve(BASE + name, name)
    return pd.read_csv(name, parse_dates=["date"], date_format="%b %d %Y")


def fit(y, x):
    f = stats.linregress(x, y)
    resid = y - f.intercept - f.slope * x
    s = np.sqrt((resid ** 2).sum() / (len(x) - 2))
    return f, resid, s


def black_scholes(S, K, t, sigma):
    d1 = (np.log(S / K) + (RATE + sigma ** 2 / 2) * t) / (sigma * np.sqrt(t))
    call = S * norm.cdf(d1) - K * np.exp(-RATE * t) * norm.cdf(d1 - sigma * np.sqrt(t))
    delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(t))
    return call, delta, gamma


# ---------- Data ----------
stocks = load("stocks.csv").pivot(index="date", columns="symbol", values="price")
market = load("sp500.csv").set_index("date")["price"].rename("SP500")
prices = stocks[STOCKS].join(market, how="inner").sort_index()
r = prices.pct_change().dropna()
n = len(r)
print(f"{len(prices)} prices, {n} returns")
print("\nSummary statistics")
print(r.agg(["mean", "median", "std", "min", "max"]).T.round(4))

# ---------- Market model for MSFT ----------
x, y = r.SP500, r.MSFT
f, resid, s = fit(y, x)
tcrit = stats.t.ppf(0.975, n - 2)
z = resid / s
print(f"\nMSFT = {f.intercept:.4f} + {f.slope:.3f} x SP500")
print(f"se {f.stderr:.3f}, t {f.slope / f.stderr:.2f}, p {f.pvalue:.2g}")
print(f"95% CI {f.slope - tcrit * f.stderr:.3f} to {f.slope + tcrit * f.stderr:.3f}")
print(f"r {f.rvalue:.3f}, R2 {f.rvalue ** 2:.3f}, s {s:.4f}")
print(f"t-ratio for slope = 1: {(f.slope - 1) / f.stderr:.2f} (critical {tcrit:.2f})")

pred = f.intercept + f.slope * 0.05
se_pred = s * np.sqrt(1 + 1 / n + (0.05 - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
print(f"Prediction at 5%: {pred:.4f}, interval {pred - tcrit * se_pred:.4f} to {pred + tcrit * se_pred:.4f}")
print(f"Market component {(f.slope * x.std()) ** 2:.4f} of total variance {y.var():.4f}")

worst = z.abs().idxmax()
g, _, _ = fit(y.drop(worst), x.drop(worst))
print(f"Without {worst:%b %Y}: slope {g.slope:.3f}, R2 {g.rvalue ** 2:.3f}")

# ---------- All stocks ----------
print("\nSlopes by stock")
for c in STOCKS:
    h, _, _ = fit(r[c], x)
    print(f"{c}: {h.slope:.2f} ({h.slope - tcrit * h.stderr:.2f} to {h.slope + tcrit * h.stderr:.2f}), R2 {h.rvalue ** 2:.3f}")

# ---------- Diagnostics ----------
leverage = 1 / n + (x - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum()
print(f"\nShapiro-Wilk p {stats.shapiro(resid).pvalue:.2g}")
print(f"|z| > 2: {(z.abs() > 2).sum()}, |z| > 3: {(z.abs() > 3).sum()}, excess kurtosis {stats.kurtosis(z):.1f}")
print(f"Lag-1 residual correlation {np.corrcoef(resid[1:], resid[:-1])[0, 1]:.2f}")
print(f"High leverage months: {(leverage > 6 / n).sum()}, largest {leverage.idxmax():%b %Y}, market {x[leverage.idxmax()]:.3f}")

# ---------- Stability over time ----------
print("\nSubperiods")
for start, end in [("2000-02", "2004-12"), ("2005-01", "2010-03")]:
    sub = r.loc[start:end]
    print(f"{start} to {end}: n={len(sub)}, market sd {sub.SP500.std():.3f}")
    for c in STOCKS:
        h, _, _ = fit(sub[c], sub.SP500)
        print(f"  {c}: slope {h.slope:.2f} (se {h.stderr:.2f}), R2 {h.rvalue ** 2:.2f}, stock sd {sub[c].std():.3f}")

# ---------- Simulated options ----------
sigma = r.MSFT.std() * np.sqrt(12)
print(f"\nVolatility {sigma:.3f}")
for K in [90, 100, 110]:
    c, d, gm = black_scholes(S0, K, T, sigma)
    print(f"K={K}: call {c:.2f}, delta {d:.3f}, gamma {gm:.3f}, elasticity {d * S0 / c:.2f}")

call0 = black_scholes(S0, 100, T, sigma)[0]
put0 = call0 - S0 + 100 * np.exp(-RATE * T)          # put-call parity
S1 = S0 * (1 + r.MSFT)
call1 = black_scholes(S1, 100, T - 1 / 12, sigma)[0]
put1 = call1 - S1 + 100 * np.exp(-RATE * (T - 1 / 12))
call_ret = call1 / call0 - 1
hedge_ret = (S1 + put1) / (S0 + put0) - 1
print(f"Put cost {put0:.2f}")
for label, base in [("MSFT", r.MSFT), ("SP500", x)]:
    h, _, _ = fit(call_ret, base)
    print(f"Call on {label}: slope {h.slope:.2f} (se {h.stderr:.2f}), R2 {h.rvalue ** 2:.3f}")

# ---------- Up and down markets ----------
up = x > 0
print(f"\nUp months {up.sum()}, down months {(~up).sum()}")
for label, ret in [("Stock", r.MSFT), ("Call", call_ret), ("Stock+put", hedge_ret)]:
    u, _, _ = fit(ret[up], x[up])
    d, _, _ = fit(ret[~up], x[~up])
    X = np.column_stack([np.ones(n), x, up, x * up]).astype(float)
    b = np.linalg.lstsq(X, ret, rcond=None)[0]
    e = ret - X @ b
    cov = np.linalg.inv(X.T @ X) * (e @ e) / (n - 4)
    print(f"{label}: up {u.slope:.2f}, down {d.slope:.2f}, R2 {u.rvalue ** 2:.2f}/{d.rvalue ** 2:.2f}, "
          f"worst {ret.min():.1%}, mean {ret.mean():.2%}, gap {b[3]:.2f} (t {b[3] / np.sqrt(cov[3, 3]):.2f})")

# ---------- Figures ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 4), dpi=160)
index = prices / prices.iloc[0] * 100
ax[0].plot(index.index, index.MSFT, label="MSFT")
ax[0].plot(index.index, index.SP500, label="S&P 500")
ax[0].legend()
ax[0].set(title="Price index (Jan 2000 = 100)")
stats.probplot(z, plot=ax[1])
ax[1].set(title="QQ plot of MSFT standardized residuals")
plt.tight_layout()
plt.savefig("data_and_diagnostics.png")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), dpi=160)
panels = [(x, r.MSFT, "S&P 500 monthly return", "MSFT monthly return", "Stock vs. market"),
          (r.MSFT, call_ret, "MSFT monthly return", "Simulated call return", "Option vs. stock")]
for a, (px, py, xl, yl, title) in zip(ax, panels):
    slope, icpt = np.polyfit(px, py, 1)
    a.scatter(px, py, s=14, alpha=0.7)
    grid = np.linspace(px.min(), px.max(), 2)
    a.plot(grid, icpt + slope * grid, "k")
    a.set(xlabel=xl, ylabel=yl, title=f"{title} (slope {slope:.2f})")
for date, label in [("2001-01-01", "Jan 2001"), ("2000-04-01", "Apr 2000")]:
    ax[0].annotate(label, (x[date], r.MSFT[date]), fontsize=8, xytext=(4, 0), textcoords="offset points")
plt.tight_layout()
plt.savefig("market_model_plots.png")

fig, a = plt.subplots(figsize=(8, 4), dpi=160)
ST = np.linspace(60, 140, 200)
a.plot(ST, ST - 100, label="Stock only")
a.plot(ST, np.maximum(ST - 100, 0) - call0, label="Call")
a.plot(ST, np.maximum(ST, 100) - 100 - put0, label="Stock + put")
a.axhline(0, c="gray", lw=0.8)
a.legend()
a.set(xlabel="Stock price at expiry ($)", ylabel="Profit per share ($)", title="Profit at expiry")
plt.tight_layout()
plt.savefig("payoffs.png")
