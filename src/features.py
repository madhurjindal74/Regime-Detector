"""Turn raw data into the features the models see. Every feature on day t uses data up to day t only."""
import numpy as np
import pandas as pd

RAW = ["log_ret", "vol_10", "ret_10d"]      # the reference notebook's style: noisy daily features
MARKET = ["ret_10", "ret_21", "downside_10", "downside_21"]
MACRO = ["log_vix", "yield_curve", "credit_spread"]
FEATURE_SETS = {"raw daily": RAW, "market": MARKET, "market+macro": MARKET + MACRO}


def build(df):
    """Return a DataFrame of features, indexed like df.

    - log_ret, vol_10, ret_10d: raw daily return, 10-day volatility and 10-day return. This is what
      the reference notebook used. Daily returns are mostly noise, so models built on them flip
      regimes constantly. Kept as a comparison.
    - ret_h: exponentially weighted average daily return (half-life h days). Recent days count more.
    - downside_h: exponentially weighted downside deviation (only negative returns count), in logs.
      Bear markets show up as large, frequent down days, so this separates regimes well.
    - log_vix: the market's own forecast of volatility. Logged because spikes are extreme.
    - yield_curve, credit_spread: macro stress indicators (an inverted curve or widening spreads
      tend to come before or during bear markets).
    """
    r = df["r_stock"]
    neg = np.minimum(r, 0) ** 2
    out = pd.DataFrame(index=df.index)
    out["log_ret"] = np.log1p(r)                          # today's return: very noisy
    out["vol_10"] = out["log_ret"].rolling(10).std()
    out["ret_10d"] = df["stock"].pct_change(10)
    for h in (10, 21):
        out[f"ret_{h}"] = r.ewm(halflife=h).mean()
        out[f"downside_{h}"] = np.log(np.sqrt(neg.ewm(halflife=h).mean()) + 1e-6)
    out["log_vix"] = np.log(df["vix"])
    out["yield_curve"] = df["yield_curve"]
    out["credit_spread"] = df["credit_spread"]
    return out.iloc[63:]   # drop the first ~3 months while the averages warm up
