"""The interface every data source implements.

A source turns tickers + a time window into float Series. It knows nothing about the parquet
store or the universe; refresh.py handles caching and merging.

Index conventions for returned Series:
* daily:    naive DatetimeIndex of dates (datetime64[ns])
* intraday: tz-aware UTC DatetimeIndex of bar start times (datetime64[ns, UTC])
"""

from typing import Protocol

import pandas as pd


class Source(Protocol):
    name: str

    def fetch_daily(self, tickers: list[str], field: str, start: pd.Timestamp,
                    end: pd.Timestamp) -> dict[str, pd.Series]:
        """Daily history for several tickers. Tickers without data are simply absent."""
        ...

    def fetch_bars(self, ticker: str, interval: int, bar_type: str, start: pd.Timestamp,
                   end: pd.Timestamp) -> pd.Series | None:
        """Close of each `interval`-minute bar for one ticker, or None if no data."""
        ...
