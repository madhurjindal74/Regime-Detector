# Stock Market Regime Detection: HMM vs Statistical Jump Model

Detects bull and bear market regimes in the S&P 500 and uses them to shift a portfolio between
**stocks (SPY), Treasury bonds (IEF) and cash**. Compares a Gaussian Hidden Markov Model with a
**statistical jump model**, which adds a penalty for switching regimes.

Everything is tested **walk-forward and out of sample (2005–2026)**: models are retrained each January
on past data only, each day is labelled using only data up to that day, and every trade pays a cost.

## Key findings

All numbers are out of sample, 2005 to Oct 2026, after 5 bps trading costs. Full tables: [`results/summary.md`](results/summary.md).

| Strategy | CAGR | Sharpe | Max drawdown | Calmar | Regime switches / yr |
|:--|--:|--:|--:|--:|--:|
| HMM, raw daily features | 7.0% | 0.56 | -13.5% | 0.52 | 7.6 |
| **Jump model, raw daily features** | **12.2%** | **0.71** | -37.7% | 0.32 | **1.0** |
| HMM, market + macro features | 6.5% | 0.57 | -14.5% | 0.45 | 3.2 |
| Jump model, market + macro features | 7.0% | 0.54 | -21.9% | 0.32 | 2.8 |
| Buy & hold SPY | 10.8% | 0.55 | -55.2% | 0.20 | – |
| 60/40 stocks/bonds | 8.3% | 0.62 | -31.4% | 0.26 | – |
| 200-day moving average | 8.1% | 0.57 | -23.5% | 0.34 | 6.2 |
| Volatility targeting (12%) | 9.1% | 0.66 | -28.8% | 0.31 | – |

1. **On noisy daily features, the HMM flips regimes about 7.6 times a year.** Its Sharpe falls from
   0.64 with no costs to 0.32 at 20 bps. The jump model on the same features switches about once a
   year, and its Sharpe barely moves (0.72 to 0.69). It had the best Sharpe of every strategy tested.
2. **Regime-based allocation cuts crash losses.** The HMM strategies limited the max drawdown to
   13–16%, against 55% for buy-and-hold. With the smoother features, both models made about +11%
   during the 2008 crisis (peak to trough) while SPY fell 55%.
3. **But the protection costs return.** The smoother-feature models stay defensive for long stretches
   after crashes (e.g. 2009–2012), so they earn 6.4–7.3% a year against 10.8% for buy-and-hold, and
   they don't beat simple volatility targeting on Sharpe.
4. **Choosing the jump penalty is the hard part.** Re-picking it each year on validation data
   jumped between 0 and 100, and a fixed penalty of 100 would have done better (Sharpe 0.62 vs 0.54).
   Tuning on a short validation window is noisy.
5. **Macro features help the HMM, not the jump model.** Adding VIX, credit spreads and the yield curve
   raised the HMM's Sharpe (0.53 → 0.57) and cut its drawdown, but did little for the jump model.

![Regimes](results/regimes.png)
![Growth of $1](results/equity_curves.png)

## How to run

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                      # first run downloads the data (about 6–8 minutes in total)
python run.py --refresh            # re-download the latest data
```

Results go to `results/`. Start with `results/summary.md`. To try different settings (regime
allocations, trading costs, penalties, test start year), edit `config.py` and rerun.

## How it works

| Step | File | What happens |
|:--|:--|:--|
| Data | `src/data.py` | SPY, IEF and VIX from Yahoo Finance; yield curve (10y–2y), Baa credit spread and 3-month T-bill from FRED. Macro data is lagged one day so the model never uses a number before it was published. |
| Features | `src/features.py` | Three sets. **Raw daily:** daily return, 10-day volatility, 10-day return. **Market:** exponentially weighted average return and downside deviation (half-lives 10 and 21 days). **Market + macro:** adds log VIX, credit spread and yield curve. |
| Models | `src/models.py` | **HMM:** 2 hidden states with Gaussian features, fit with EM from 5 random starts. **Jump model:** minimises distance to each regime's center plus a penalty λ for every switch, fit by alternating dynamic programming and center updates. |
| Testing | `src/backtest.py` | Walk-forward from 2005 with an expanding training window, retrained every January. Regimes are labelled with a **forward-only pass**, so no future data is used. The jump penalty is chosen each year on the last 4 years of training data. |
| Portfolio | `config.py` | Bull: 100% SPY. Bear: 50% IEF, 50% cash (T-bills). Weights set at the close are held the next day, and each change pays 5 bps per unit of turnover. |
| Metrics | `src/metrics.py` | CAGR, volatility, Sharpe and Sortino (vs T-bills), max drawdown, Calmar, CVaR 5%, turnover, regime switches. |

### Avoiding lookahead bias

The most common bug in regime-detection projects is fitting the model on the whole dataset and then
"trading" on its labels. hmmlearn's `predict` and `predict_proba` also use the entire sequence, so the
label for a day in 2008 would depend on later 2008 data. This project:

- trains each year's models only on data before that year,
- labels days with a forward filter (HMM) or a forward dynamic-programming pass (jump model),
- standardises features with training-period statistics only,
- picks the jump penalty on validation years that come before the test year.

**Check:** cutting the dataset off at 30 June 2015 and rerunning gives exactly the same 2015 labels as
the full run.

## Limitations

- Results depend on a few big calls: the raw-feature jump model made only 22 switches in 21 years,
  so a handful of good exits (late 2008, COVID) drive most of its outperformance.
- The bull/bear weights are fixed by hand, not optimised.
- Weights are assumed to be rebalanced daily to target, but costs are only charged when targets change.
- Before IEF starts trading (mid-2002), bonds are assumed to earn the T-bill rate. This only affects
  early validation windows, not the 2005+ test period.
