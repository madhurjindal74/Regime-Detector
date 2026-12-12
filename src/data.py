"""Download market and macro data once, cache it in data/, and line it up by trading day."""
from pathlib import Path

import pandas as pd
import yfinance as yf

import config

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICES_FILE = DATA_DIR / "prices.csv"
MACRO_FILE = DATA_DIR / "macro.csv"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def download(refresh=False):
    """Save daily prices (Yahoo Finance) and macro series (FRED) to data/. Skips files that exist."""
    DATA_DIR.mkdir(exist_ok=True)

    if refresh or not PRICES_FILE.exists():
        tickers = [config.STOCK, config.BOND, config.VIX]
        raw = yf.download(tickers, start=config.START, auto_adjust=True, progress=False)
        prices = raw["Close"][tickers]
        prices.columns = ["stock", "bond", "vix"]
        prices.to_csv(PRICES_FILE)
        print(f"Saved {PRICES_FILE.name}: {len(prices)} days")

    if refresh or not MACRO_FILE.exists():
        series = []
        for name, code in config.FRED_SERIES.items():
            s = pd.read_csv(FRED_URL.format(code), index_col=0, parse_dates=True, na_values=".")
            series.append(s.iloc[:, 0].rename(name))
        macro = pd.concat(series, axis=1).loc[config.START:]
        macro.to_csv(MACRO_FILE)
        print(f"Saved {MACRO_FILE.name}: {len(macro)} days")


def load():
    """Return one table indexed by SPY trading days with prices, daily returns and macro data.

    Macro data is lagged by one day: FRED values for day t are not always published by the
    close of day t, so using them on day t would be a small lookahead.
    """
    download()
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)
    macro = pd.read_csv(MACRO_FILE, index_col=0, parse_dates=True)

    df = prices.dropna(subset=["stock"]).copy()
    macro = macro.reindex(df.index.union(macro.index)).ffill().reindex(df.index).shift(1)
    df = df.join(macro)
    df["vix"] = df["vix"].ffill()

    df["r_stock"] = df["stock"].pct_change()
    df["r_bond"] = df["bond"].pct_change()
    df["r_cash"] = df["tbill"] / 100 / 252          # T-bill rate turned into a daily return
    return df.iloc[1:]
