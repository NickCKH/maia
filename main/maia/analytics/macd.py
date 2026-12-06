import numpy as np
import pandas as pd

from maia import settings


def compute_macd(price: pd.Series, fast: int = settings.MACD_FAST, slow: int = settings.MACD_SLOW,
                 signal: int = settings.MACD_SIGNAL) -> pd.DataFrame:
    """MACD line (EMA fast - EMA slow), signal line (EMA of MACD) and histogram (MACD - signal)."""
    price = price.dropna().astype(float)
    macd = price.ewm(span=fast, adjust=False).mean() - price.ewm(span=slow, adjust=False).mean()
    sig = macd.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": macd, "signal": sig, "hist": macd - sig})


def detect_crossovers(hist: pd.Series) -> pd.Series:
    """Crossover bars: +1 bullish (histogram turns positive), -1 bearish (turns negative).

    A bar where MACD exactly equals the signal (hist == 0) is not itself a crossover. A cross is
    registered only on the bar where the histogram's sign strictly flips relative to the last
    non-zero sign, so +, 0, - gives one bearish cross, on the '-' bar.
    Returns a Series indexed by the crossover bars only.
    """
    sign = pd.Series(np.sign(hist.to_numpy()), index=hist.index).replace(0.0, np.nan)
    prev = sign.ffill().shift(1)
    is_cross = sign.notna() & prev.notna() & (sign != prev)
    return sign[is_cross].astype(int)
