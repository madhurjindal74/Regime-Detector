"""Run the whole project: data -> features -> walk-forward models -> backtests -> results/.

    python run.py              # uses cached data in data/ if it exists
    python run.py --refresh    # re-download the latest data first
"""
import sys
import time
from pathlib import Path

import pandas as pd

import config
from src import backtest as bt
from src import data, features, plots
from src.metrics import summary

RESULTS = Path(__file__).resolve().parent / "results"
CRISES = {   # peak-to-trough dates of the S&P 500
    "2008 financial crisis": ("2007-10-09", "2009-03-09"),
    "2011 debt-ceiling selloff": ("2011-04-29", "2011-10-03"),
    "2018 Q4 selloff": ("2018-09-20", "2018-12-24"),
    "2020 COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 rate-hike bear market": ("2022-01-03", "2022-10-12"),
}


def main():
    RESULTS.mkdir(exist_ok=True)
    data.download(refresh="--refresh" in sys.argv)
    df = data.load()
    feats = features.build(df)
    test_start = pd.Timestamp(f"{config.FIRST_TEST_YEAR}-01-01")

    # ---- 1. Regime models, walk-forward ----
    labels, penalties = {}, {}
    for kind in ("hmm", "jump"):
        for fs, cols in features.FEATURE_SETS.items():
            name = f"{'HMM' if kind == 'hmm' else 'Jump model'} ({fs})"
            t0 = time.time()
            X = feats[cols].dropna()
            labels[name], penalties[name] = bt.walk_forward(df, X, kind)
            print(f"{name}: done in {time.time() - t0:.0f}s")
    pd.DataFrame(labels).to_csv(RESULTS / "regime_labels.csv")
    pd.DataFrame(penalties).drop(columns=[k for k in penalties if k.startswith("HMM")]) \
        .to_csv(RESULTS / "jump_penalty_by_year.csv", index_label="year")

    # ---- 2. Strategy weights: regime models + baselines ----
    weights = {name: bt.regime_weights(b) for name, b in labels.items()}
    weights.update({
        "Buy & hold SPY": bt.buy_and_hold(df),
        "60/40 stocks/bonds": bt.sixty_forty(df),
        "200-day moving average": bt.moving_average(df),
        "Volatility targeting (12%)": bt.vol_target(df),
    })
    ma_bull = (weights["200-day moving average"]["stock"] == 1).astype(int)

    # ---- 3. Backtest over the out-of-sample period ----
    rets, table = {}, {}
    for name, w in weights.items():
        r, turnover = bt.portfolio_returns(w, df)
        r, turnover = r[r.index >= test_start], turnover[turnover.index >= test_start]
        bull = labels.get(name, ma_bull if "moving" in name else None)
        rets[name] = r
        table[name] = summary(r, df["r_cash"], turnover, None if bull is None else bull[bull.index >= test_start])
    table = pd.DataFrame(table).T
    table.to_csv(RESULTS / "performance.csv", float_format="%.4f")
    rets = pd.DataFrame(rets).dropna()

    # ---- 4. Robustness: trading costs ----
    costs = {}
    for name in list(labels) + ["200-day moving average"]:
        costs[name] = {}
        for c in config.COST_SENSITIVITY:
            r, _ = bt.portfolio_returns(weights[name], df, cost_bps=c)
            costs[name][f"Sharpe @ {c} bps"] = summary(r[r.index >= test_start], df["r_cash"])["Sharpe"]
    costs = pd.DataFrame(costs).T
    costs.to_csv(RESULTS / "cost_sensitivity.csv", float_format="%.3f")

    # ---- 4b. Robustness: what if the jump penalty were fixed instead of re-picked each year? ----
    X = feats[features.FEATURE_SETS["market+macro"]].dropna()
    lam_table = {}
    for lam in config.JUMP_PENALTIES:
        bull, _ = bt.walk_forward(df, X, "jump", fixed_lam=lam)
        r, turnover = bt.portfolio_returns(bt.regime_weights(bull), df)
        lam_table[f"penalty = {lam}"] = summary(r[r.index >= test_start], df["r_cash"],
                                                turnover[turnover.index >= test_start], bull)
    lam_table = pd.DataFrame(lam_table).T[["CAGR", "Sharpe", "Max drawdown", "Calmar", "Switches / yr"]]
    lam_table.to_csv(RESULTS / "jump_penalty_sensitivity.csv", float_format="%.4f")
    print("Jump penalty sensitivity: done")

    # ---- 5. Crises: how much each strategy lost, and how much of the time each model said "bear" ----
    crisis_ret, crisis_bear = {}, {}
    for crisis, (a, b) in CRISES.items():
        crisis_ret[crisis] = (1 + rets.loc[a:b]).prod() - 1
        crisis_bear[crisis] = {n: 1 - l.loc[a:b].mean() for n, l in labels.items()}
        crisis_bear[crisis]["200-day moving average"] = 1 - ma_bull.loc[a:b].mean()
    crisis_ret = pd.DataFrame(crisis_ret)
    crisis_bear = pd.DataFrame(crisis_bear)
    crisis_ret.to_csv(RESULTS / "crisis_returns.csv", float_format="%.4f")
    crisis_bear.to_csv(RESULTS / "crisis_time_in_bear.csv", float_format="%.3f")

    # ---- 6. What each regime looks like (main model) ----
    main = "Jump model (market+macro)"
    lab = labels[main]
    profile = pd.DataFrame({
        "SPY return (ann.)": df["r_stock"].groupby(lab).mean() * 252,
        "SPY volatility (ann.)": df["r_stock"].groupby(lab).std() * 252 ** 0.5,
        "IEF return (ann.)": df["r_bond"].groupby(lab).mean() * 252,
        "VIX": df["vix"].groupby(lab).mean(),
        "Credit spread (%)": df["credit_spread"].groupby(lab).mean(),
        "Yield curve 10y-2y (%)": df["yield_curve"].groupby(lab).mean(),
        "% of days": lab.value_counts(normalize=True),
        "Avg regime length (days)": lab.groupby((lab != lab.shift()).cumsum()).agg(["first", "size"])
                                     .groupby("first")["size"].mean(),
    }).rename(index={1: "Bull", 0: "Bear"})
    profile.to_csv(RESULTS / "regime_profile.csv", float_format="%.3f")

    # ---- 7. Charts and a readable summary ----
    plots.make_all(df, labels, rets, RESULTS)
    write_summary(table, costs, lam_table, crisis_ret, crisis_bear, profile, penalties[main])
    print(f"\nResults saved to {RESULTS}/  (start with results/summary.md)")


def write_summary(table, costs, lam_table, crisis_ret, crisis_bear, profile, penalties):
    pct = ["CAGR", "Volatility", "Max drawdown", "CVaR 5% (daily)", "% days bull"]
    t = table.copy()
    for c in pct:
        t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.1%}" if c != "CVaR 5% (daily)" else f"{v:.2%}")
    for c in ["Sharpe", "Sortino", "Calmar", "Turnover / yr", "Switches / yr"]:
        t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    lines = [
        "# Results (out of sample)\n",
        f"Test period: {config.FIRST_TEST_YEAR} to latest data. Every model is retrained each January on past data only.",
        f"Trading cost: {config.COST_BPS} bps per unit of turnover. Bull = {config.ALLOCATION['bull']}, "
        f"bear = {config.ALLOCATION['bear']}.\n",
        "## Performance\n", t.to_markdown(), "\n",
        "## Sharpe ratio at different trading costs\n", costs.round(2).to_markdown(), "\n",
        "## Jump model (market+macro) with a fixed penalty instead of re-picking it each year\n",
        "Penalty 0 = plain k-means clustering. Not used to choose the model; it shows how sensitive results are.\n",
        lam_table.round(3).to_markdown(), "\n",
        "## Return during each crisis (peak to trough of the S&P 500)\n",
        crisis_ret.T.map(lambda v: f"{v:.1%}").to_markdown(), "\n",
        "## Share of each crisis spent in the bear regime\n",
        crisis_bear.T.map(lambda v: f"{v:.0%}").to_markdown(), "\n",
        "## What the regimes look like (jump model, market+macro)\n", profile.round(3).to_markdown(), "\n",
        "## Jump penalty picked each year (jump model, market+macro)\n",
        ", ".join(f"{y}: {p}" for y, p in penalties.items()), "\n",
    ]
    (RESULTS / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
