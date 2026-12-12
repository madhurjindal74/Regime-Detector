# Results (out of sample)

Test period: 2005 to latest data. Every model is retrained each January on past data only.
Trading cost: 5 bps per unit of turnover. Bull = {'stock': 1.0, 'bond': 0.0, 'cash': 0.0}, bear = {'stock': 0.0, 'bond': 0.5, 'cash': 0.5}.

## Performance

|                            | CAGR   | Volatility   |   Sharpe |   Sortino | Max drawdown   |   Calmar | CVaR 5% (daily)   |   Turnover / yr |   Switches / yr | % days bull   |
|:---------------------------|:-------|:-------------|---------:|----------:|:---------------|---------:|:------------------|----------------:|----------------:|:--------------|
| HMM (raw daily)            | 7.0%   | 9.6%         |     0.56 |      0.78 | -13.5%         |     0.52 | -1.56%            |           15.25 |            7.63 | 64.4%         |
| HMM (market)               | 6.4%   | 9.2%         |     0.53 |      0.72 | -16.2%         |     0.4  | -1.50%            |            7.17 |            3.58 | 61.3%         |
| HMM (market+macro)         | 6.5%   | 8.5%         |     0.57 |      0.78 | -14.5%         |     0.45 | -1.39%            |            6.43 |            3.22 | 54.4%         |
| Jump model (raw daily)     | 12.2%  | 15.2%        |     0.71 |      1.01 | -37.7%         |     0.32 | -2.35%            |            2.02 |            1.01 | 93.5%         |
| Jump model (market)        | 7.3%   | 10.8%        |     0.54 |      0.73 | -20.2%         |     0.36 | -1.75%            |            8.09 |            4.04 | 72.5%         |
| Jump model (market+macro)  | 7.0%   | 10.3%        |     0.54 |      0.73 | -21.9%         |     0.32 | -1.68%            |            5.51 |            2.76 | 69.2%         |
| Buy & hold SPY             | 10.8%  | 18.9%        |     0.55 |      0.77 | -55.2%         |     0.2  | -2.88%            |            0    |                 |               |
| 60/40 stocks/bonds         | 8.3%   | 10.9%        |     0.62 |      0.89 | -31.4%         |     0.26 | -1.62%            |            0    |                 |               |
| 200-day moving average     | 8.1%   | 11.8%        |     0.57 |      0.78 | -23.5%         |     0.34 | -1.90%            |           12.31 |            6.16 | 80.4%         |
| Volatility targeting (12%) | 9.1%   | 11.5%        |     0.66 |      0.91 | -28.8%         |     0.31 | -1.75%            |            6.38 |                 |               |


## Sharpe ratio at different trading costs

|                           |   Sharpe @ 0 bps |   Sharpe @ 5 bps |   Sharpe @ 10 bps |   Sharpe @ 20 bps |
|:--------------------------|-----------------:|-----------------:|------------------:|------------------:|
| HMM (raw daily)           |             0.64 |             0.56 |              0.48 |              0.32 |
| HMM (market)              |             0.57 |             0.53 |              0.49 |              0.41 |
| HMM (market+macro)        |             0.61 |             0.57 |              0.54 |              0.46 |
| Jump model (raw daily)    |             0.72 |             0.71 |              0.71 |              0.69 |
| Jump model (market)       |             0.57 |             0.54 |              0.5  |              0.42 |
| Jump model (market+macro) |             0.56 |             0.54 |              0.51 |              0.46 |
| 200-day moving average    |             0.62 |             0.57 |              0.52 |              0.41 |


## Jump model (market+macro) with a fixed penalty instead of re-picking it each year

Penalty 0 = plain k-means clustering. Not used to choose the model; it shows how sensitive results are.

|               |   CAGR |   Sharpe |   Max drawdown |   Calmar |   Switches / yr |
|:--------------|-------:|---------:|---------------:|---------:|----------------:|
| penalty = 0   |  0.053 |    0.388 |         -0.231 |    0.23  |          11.67  |
| penalty = 5   |  0.067 |    0.517 |         -0.196 |    0.342 |           4.135 |
| penalty = 10  |  0.066 |    0.503 |         -0.227 |    0.289 |           3.584 |
| penalty = 25  |  0.074 |    0.568 |         -0.238 |    0.312 |           2.389 |
| penalty = 50  |  0.075 |    0.57  |         -0.291 |    0.258 |           1.838 |
| penalty = 100 |  0.082 |    0.62  |         -0.167 |    0.49  |           1.011 |


## Return during each crisis (peak to trough of the S&P 500)

|                            | HMM (raw daily)   | HMM (market)   | HMM (market+macro)   | Jump model (raw daily)   | Jump model (market)   | Jump model (market+macro)   | Buy & hold SPY   | 60/40 stocks/bonds   | 200-day moving average   | Volatility targeting (12%)   |
|:---------------------------|:------------------|:---------------|:---------------------|:-------------------------|:----------------------|:----------------------------|:-----------------|:---------------------|:-------------------------|:-----------------------------|
| 2008 financial crisis      | -1.8%             | 10.8%          | 10.8%                | -37.2%                   | 10.8%                 | 10.8%                       | -54.8%           | -31.0%               | -6.7%                    | -28.1%                       |
| 2011 debt-ceiling selloff  | -2.7%             | -5.2%          | 6.8%                 | -21.9%                   | -4.8%                 | -0.0%                       | -18.4%           | -6.2%                | -4.4%                    | -13.9%                       |
| 2018 Q4 selloff            | -1.9%             | -4.3%          | -4.3%                | -18.7%                   | -6.1%                 | -10.9%                      | -18.7%           | -10.4%               | -9.5%                    | -12.9%                       |
| 2020 COVID crash           | -2.0%             | -2.0%          | -2.0%                | -6.2%                    | -2.0%                 | -5.4%                       | -33.4%           | -18.9%               | -16.6%                   | -13.3%                       |
| 2022 rate-hike bear market | -6.7%             | -11.2%         | -12.3%               | -24.1%                   | -13.4%                | -19.5%                      | -24.1%           | -20.5%               | -17.1%                   | -14.3%                       |


## Share of each crisis spent in the bear regime

|                            | HMM (raw daily)   | HMM (market)   | HMM (market+macro)   | Jump model (raw daily)   | Jump model (market)   | Jump model (market+macro)   | 200-day moving average   |
|:---------------------------|:------------------|:---------------|:---------------------|:-------------------------|:----------------------|:----------------------------|:-------------------------|
| 2008 financial crisis      | 92%               | 100%           | 100%                 | 63%                      | 100%                  | 100%                        | 88%                      |
| 2011 debt-ceiling selloff  | 45%               | 50%            | 100%                 | 20%                      | 58%                   | 68%                         | 40%                      |
| 2018 Q4 selloff            | 79%               | 77%            | 77%                  | 0%                       | 58%                   | 73%                         | 56%                      |
| 2020 COVID crash           | 88%               | 88%            | 88%                  | 58%                      | 88%                   | 79%                         | 67%                      |
| 2022 rate-hike bear market | 94%               | 95%            | 95%                  | 0%                       | 79%                   | 77%                         | 78%                      |


## What the regimes look like (jump model, market+macro)

|      |   SPY return (ann.) |   SPY volatility (ann.) |   IEF return (ann.) |    VIX |   Credit spread (%) |   Yield curve 10y-2y (%) |   % of days |   Avg regime length (days) |
|:-----|--------------------:|------------------------:|--------------------:|-------:|--------------------:|-------------------------:|------------:|---------------------------:|
| Bear |               0.081 |                   0.29  |               0.082 | 27.5   |               2.976 |                    1.211 |       0.308 |                     56.4   |
| Bull |               0.138 |                   0.118 |               0.011 | 15.364 |               2.138 |                    0.841 |       0.692 |                    122.387 |


## Jump penalty picked each year (jump model, market+macro)

2005: 100, 2006: 50, 2007: 100, 2008: 100, 2009: 100, 2010: 25, 2011: 0, 2012: 5, 2013: 50, 2014: 0, 2015: 50, 2016: 100, 2017: 5, 2018: 5, 2019: 10, 2020: 25, 2021: 25, 2022: 25, 2023: 100, 2024: 25, 2025: 100, 2026: 100

