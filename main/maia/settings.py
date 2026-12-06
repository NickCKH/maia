"""Project-wide settings. Paths can be moved with environment variables so data and logs can live
outside the repo (e.g. MAIA_DATA_DIR=D:\\maia_data)."""

import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(os.environ.get("MAIA_CONFIG_DIR", REPO_ROOT / "config"))
DATA_DIR = Path(os.environ.get("MAIA_DATA_DIR", REPO_ROOT / "data"))
LOG_DIR = Path(os.environ.get("MAIA_LOG_DIR", REPO_ROOT / "logs"))
# Seasonality keeps its own daily-only store (10y+ of history), separate from the screener's data.
SEAS_DATA_DIR = Path(os.environ.get("MAIA_SEAS_DATA_DIR", DATA_DIR / "seasonality"))
# Rates RV keeps its own daily store of curve tenors and the clean curve panels built from it.
RATESRV_DATA_DIR = Path(os.environ.get("MAIA_RATESRV_DATA_DIR", DATA_DIR / "ratesrv"))

# Frequencies stored and screened. "30min" is a Bloomberg intraday bar size.
FREQUENCIES = ("daily", "30min")
INTRADAY_MINUTES = {"30min": 30}

# History pulled for a brand-new asset. Bloomberg keeps only ~6 months of intraday bars.
DAILY_HISTORY_YEARS = 5
INTRADAY_HISTORY_MONTHS = 6

# Display timezone for intraday timestamps (stored in UTC).
DISPLAY_TZ = "Asia/Singapore"
DISPLAY_TZ_LABEL = "SGT"

# Indicator parameters
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
GRADIENT_VOL_WINDOW = 20  # bars used to normalise the 1-bar MACD gradient

# Bull / bear flag (analytics/flag.py), always on daily bars
FLAG_WINDOW = 21          # ~1 month of daily bars
FLAG_FLAT_TOL = 0.10      # swing-to-swing step within ±10% of the swings' price range = "roughly the same"
FLAG_SLIGHT_TOL = 0.25    # highs (bull) / lows (bear) drifting the wrong way by <= 25% = "slightly"

# Screener columns computed from daily data regardless of the active timeframe
ZSCORE_WINDOWS = {"z_6m": 126, "z_1y": 252}          # daily bars
CHANGE_WINDOWS = {"chg_1d": 1, "chg_1w": 5, "chg_1m": 21}  # daily bars

# An asset is stale if its last bar lags the newest bar in the universe by more than this.
STALE_TOLERANCE = {"daily": pd.Timedelta(days=4), "30min": pd.Timedelta(hours=8)}

# How much history the detail chart shows by default
CHART_LOOKBACK = {"daily": pd.DateOffset(years=1), "30min": pd.DateOffset(months=1)}

# Analytics window: lookbacks for beta / correlation / DTW, ending at the time slicer's end.
# A lookback that reaches before the slicer's start is left blank (not enough data in the window).
ANALYTICS_WINDOWS = {
    "daily": {"1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3), "6M": pd.DateOffset(months=6)},
    "30min": {"3D": pd.DateOffset(days=3), "1W": pd.DateOffset(weeks=1), "1M": pd.DateOffset(months=1)},
}
ANALYTICS_MIN_OBS = 8        # fewer overlapping returns than this -> blank
BETA_SATURATION = 2.0        # |beta| >= this shows at the bold red/green poles
DTW_MAX_POINTS = 400         # longer DTW inputs are thinned evenly (DTW cost grows with n x m)

SERVER_HOST = os.environ.get("MAIA_HOST", "127.0.0.1")
SERVER_PORT = int(os.environ.get("MAIA_PORT", "6777"))
