"""Walk-forward testing and portfolio returns.

Walk-forward = for each test year Y:
    1. train only on data BEFORE year Y,
    2. label every day of year Y using only data up to that day,
    3. move to year Y+1 and repeat (the training window grows by one year each time).
So every result reported is out of sample.
"""
import numpy as np
import pandas as pd

import config
from src.metrics import sharpe
from src.models import HMMRegimes, JumpModel


def bull_mask(model, X_train, r_train):
    """Which model regimes count as 'bull'? The one with the higher average stock return in the
    training data. (Model regime numbers are arbitrary, so they can't be hard-coded.)"""
    labels = model.model.predict(model.scaler.transform(X_train)) if isinstance(model, HMMRegimes) \
        else model.train_labels
    means = [r_train[labels == k].mean() if (labels == k).any() else -np.inf for k in range(config.N_REGIMES)]
    return np.arange(config.N_REGIMES) == int(np.argmax(means))


def make_model(kind, lam=None):
    if kind == "hmm":
        return HMMRegimes(config.N_REGIMES, config.HMM_SEEDS)
    return JumpModel(lam, config.N_REGIMES, config.JUMP_INITS)


def fit_and_label(kind, X, r, train_end, label_end, lam=None):
    """Train on days before `train_end`, return a 1 (bull) / 0 (bear) label for days up to `label_end`."""
    train = X.index < train_end
    model = make_model(kind, lam).fit(X[train].values)
    is_bull = bull_mask(model, X[train].values, r[train].values)
    upto = X.index < label_end
    states = model.online_states(X[upto].values)
    return pd.Series(is_bull[states].astype(int), index=X.index[upto])


def regime_weights(bull):
    """Turn a bull/bear series into target portfolio weights (stock, bond, cash)."""
    a = config.ALLOCATION
    w = pd.DataFrame({k: np.where(bull == 1, a["bull"][k], a["bear"][k]) for k in ("stock", "bond", "cash")},
                     index=bull.index)
    return w


def portfolio_returns(weights, df, cost_bps=config.COST_BPS):
    """Daily returns of a strategy.

    Weights decided at the close of day t are held during day t+1 (hence the shift), and every
    change in weights pays `cost_bps` per unit of turnover. Assumes the target weights are
    rebalanced daily, but costs are only charged when the targets change.
    """
    w = weights.reindex(df.index).ffill().dropna()
    held = w.shift(1).dropna()
    rets = df.loc[held.index, ["r_stock", "r_bond", "r_cash"]].copy()
    rets["r_bond"] = rets["r_bond"].fillna(rets["r_cash"])   # IEF starts in 2002; before that, bonds earn cash
    rets = rets.fillna(0).values
    gross = (held.values * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).shift(1).loc[held.index].fillna(0)
    return pd.Series(gross, index=held.index) - turnover * cost_bps / 1e4, turnover


def pick_penalty(X, r, df, train_end):
    """Choose the jump penalty using only training data: fit on the early part of the training
    window, test each penalty on its last few years (validation), keep the best Sharpe."""
    year = pd.Timestamp(train_end).year
    val_start = pd.Timestamp(f"{year - config.VALIDATION_YEARS}-01-01")
    scores = {}
    for lam in config.JUMP_PENALTIES:
        bull = fit_and_label("jump", X, r, val_start, train_end, lam)
        past = df[df.index < train_end]                       # never score on test-year data
        rets, _ = portfolio_returns(regime_weights(bull[bull.index >= val_start]), past)
        scores[lam] = sharpe(rets, past["r_cash"])
    return max(scores, key=scores.get)


def walk_forward(df, X, kind, fixed_lam=None):
    """Out-of-sample bull/bear labels for every day from FIRST_TEST_YEAR on, plus the penalty used each year.
    For the jump model the penalty is re-picked each year on validation data, unless `fixed_lam` is given."""
    r = df["r_stock"].reindex(X.index)
    last_year = X.index[-1].year
    labels, penalties = [], {}
    for year in range(config.FIRST_TEST_YEAR, last_year + 1):
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        lam = None
        if kind == "jump":
            lam = fixed_lam if fixed_lam is not None else pick_penalty(X, r, df, start)
        bull = fit_and_label(kind, X, r, start, end, lam)
        labels.append(bull[bull.index >= start])
        penalties[year] = lam
    return pd.concat(labels), penalties


# ---------- Baselines ----------

def buy_and_hold(df):
    return pd.DataFrame({"stock": 1.0, "bond": 0.0, "cash": 0.0}, index=df.index)


def sixty_forty(df):
    return pd.DataFrame(config.SIXTY_FORTY, index=df.index)


def moving_average(df):
    """Bull if SPY closes above its 200-day average. Same bull/bear weights as the regime models."""
    bull = (df["stock"] > df["stock"].rolling(config.MA_WINDOW).mean()).astype(int)
    return regime_weights(bull)


def vol_target(df):
    """Hold enough SPY to target 12% volatility (never more than 100%), the rest in cash."""
    vol = df["r_stock"].rolling(config.VOL_WINDOW).std() * np.sqrt(252)
    w_stock = (config.VOL_TARGET / vol).clip(upper=1.0)
    return pd.DataFrame({"stock": w_stock, "bond": 0.0, "cash": 1 - w_stock}, index=df.index)
