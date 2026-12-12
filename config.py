"""All the settings in one place. Change things here, then rerun `python run.py`."""

# ---------- Data ----------
START = "1993-02-01"          # SPY starts trading in late Jan 1993
STOCK = "SPY"                 # S&P 500 ETF
BOND = "IEF"                  # 7-10 year US Treasury ETF (starts mid-2002)
VIX = "^VIX"                  # CBOE volatility index
FRED_SERIES = {
    "yield_curve": "T10Y2Y",  # 10y minus 2y Treasury yield (%)
    "credit_spread": "BAA10Y",  # Baa corporate yield minus 10y Treasury (%)
    "tbill": "DTB3",          # 3-month T-bill rate (%), used as the cash return
}

# ---------- Walk-forward testing ----------
FIRST_TEST_YEAR = 2005        # models are trained on 1993-2004 before the first test year
VALIDATION_YEARS = 4          # last N years of each training window are used to pick the jump penalty

# ---------- Models ----------
N_REGIMES = 2                 # bull and bear
JUMP_PENALTIES = [0, 5, 10, 25, 50, 100]   # candidate jump penalties (0 = no penalty = k-means)
HMM_SEEDS = 5                 # HMM is fit from several random starts; the best fit is kept
JUMP_INITS = 10               # same idea for the jump model

# ---------- Portfolio ----------
# Target weights in each regime (must add up to 1). "cash" earns the T-bill rate.
ALLOCATION = {
    "bull": {"stock": 1.0, "bond": 0.0, "cash": 0.0},
    "bear": {"stock": 0.0, "bond": 0.5, "cash": 0.5},
}
COST_BPS = 5                  # trading cost per unit of turnover, in basis points (5 bps = 0.05%)
COST_SENSITIVITY = [0, 5, 10, 20]

# ---------- Baselines ----------
MA_WINDOW = 200               # moving-average rule: bull if price is above its 200-day average
VOL_TARGET = 0.12             # volatility targeting: aim for 12% annual volatility
VOL_WINDOW = 21               # ... using the last 21 trading days to estimate volatility
SIXTY_FORTY = {"stock": 0.6, "bond": 0.4, "cash": 0.0}
