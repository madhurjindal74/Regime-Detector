"""Performance and risk metrics, the way a portfolio manager would judge a strategy."""
import numpy as np
import pandas as pd

DAYS = 252


def sharpe(r, cash):
    """Average return above cash, per unit of volatility, annualized."""
    ex = r - cash.reindex(r.index).fillna(0)
    return ex.mean() / ex.std() * np.sqrt(DAYS) if ex.std() > 0 else 0.0


def summary(r, cash, turnover=None, bull=None):
    wealth = (1 + r).cumprod()
    years = len(r) / DAYS
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    drawdown = wealth / wealth.cummax() - 1
    ex = r - cash.reindex(r.index).fillna(0)
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(DAYS)
    worst = r[r <= r.quantile(0.05)]
    out = {
        "CAGR": cagr,
        "Volatility": r.std() * np.sqrt(DAYS),
        "Sharpe": sharpe(r, cash),
        "Sortino": ex.mean() * DAYS / downside if downside > 0 else np.nan,
        "Max drawdown": drawdown.min(),
        "Calmar": cagr / -drawdown.min() if drawdown.min() < 0 else np.nan,
        "CVaR 5% (daily)": worst.mean(),                 # average loss on the worst 5% of days
        "Turnover / yr": turnover.sum() / years if turnover is not None else np.nan,
        "Switches / yr": bull.diff().abs().sum() / years if bull is not None else np.nan,
        "% days bull": bull.mean() if bull is not None else np.nan,
    }
    return pd.Series(out)
