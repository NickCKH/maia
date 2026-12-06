"""Bloomberg adapter via xbbg. xbbg/blpapi are imported on first use, so the dashboard and tests
never need a terminal."""

import warnings

import pandas as pd

# xbbg >= 1.8 warns on every request that its 'ticker' column will be renamed 'security'.
# fetch_daily already accepts either name, so the warning is just console noise.
warnings.filterwarnings("ignore", message=r"xbbg results name the security column", category=FutureWarning)


class BloombergSource:
    name = "bloomberg"

    def __init__(self):
        from xbbg import blp  # noqa: PLC0415 - lazy on purpose

        self._blp = blp

    def fetch_daily(self, tickers, field, start, end):
        raw = self._blp.bdh(list(tickers), field, start_date=start.strftime("%Y-%m-%d"),
                            end_date=end.strftime("%Y-%m-%d"), Per="D")
        # xbbg >= 1.x returns a long narwhals frame (ticker/date/field/value);
        # older versions return a wide pandas frame with (ticker, field) columns.
        if hasattr(raw, "to_pandas"):
            raw = raw.to_pandas()
        if len(raw) == 0:
            return {}
        if {"date", "value"}.issubset(raw.columns):
            key = "security" if "security" in raw.columns else "ticker"
            wide = raw.pivot_table(index="date", columns=key, values="value", aggfunc="last")
        else:
            wide = raw.copy()
            if isinstance(wide.columns, pd.MultiIndex):
                wide.columns = wide.columns.get_level_values(0)
        wide.index = pd.to_datetime(wide.index).as_unit("ns")
        return {t: _clean(wide[t]) for t in tickers if t in wide.columns and wide[t].notna().any()}

    def fetch_bars(self, ticker, interval, bar_type, start, end):
        raw = self._blp.bdib(ticker, start_datetime=start.strftime("%Y-%m-%d %H:%M"),
                             end_datetime=end.strftime("%Y-%m-%d %H:%M"), interval=interval, typ=bar_type)
        if hasattr(raw, "to_pandas"):
            raw = raw.to_pandas()
        if len(raw) == 0:
            return None
        if "time" in raw.columns:  # xbbg >= 1.x: long frame with time/open/high/low/close
            closes = pd.Series(raw["close"].to_numpy(), index=pd.to_datetime(raw["time"], utc=True))
        else:  # older xbbg: time-indexed frame with (ticker, field) columns
            closes = (raw.xs("close", axis=1, level=-1).iloc[:, 0]
                      if isinstance(raw.columns, pd.MultiIndex) else raw["close"])
            closes.index = pd.to_datetime(closes.index, utc=True)
        closes.index = closes.index.as_unit("ns")
        closes = _clean(closes)
        return closes if not closes.empty else None


def _clean(s: pd.Series) -> pd.Series:
    return s.astype(float).dropna().sort_index()
