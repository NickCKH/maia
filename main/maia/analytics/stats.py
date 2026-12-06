import numpy as np
import pandas as pd

from maia.universe import AssetType


def zscore_last(s: pd.Series, window: int) -> float:
    """z-score of the latest value against the trailing `window` values (inclusive)."""
    s = s.dropna()
    if len(s) < window:
        return np.nan
    tail = s.iloc[-window:]
    sd = tail.std(ddof=1)
    return float((tail.iloc[-1] - tail.mean()) / sd) if sd > 0 else np.nan


def change_last(s: pd.Series, bars: int, atype: AssetType) -> float:
    """Move over the last `bars` bars in the asset type's convention (% or scaled diff)."""
    s = s.dropna()
    if len(s) <= bars:
        return np.nan
    return float(atype.move(s.iloc[-1 - bars], s.iloc[-1]))
