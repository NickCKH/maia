from collections.abc import Iterable, Mapping

import pandas as pd


def compute_combo(series: Mapping[str, pd.Series], legs: Iterable[tuple[str, float]]) -> pd.Series:
    """sum(weight * leg) on the legs' shared index (inner join). (+1, -1) is a spread,
    (+1, -2, +1) a fly. History is only as long as the shortest leg."""
    legs = list(legs)
    frame = pd.concat({stem: series[stem] for stem, _ in legs}, axis=1, join="inner").dropna()
    out = sum(frame[stem] * w for stem, w in legs)
    if not isinstance(out, pd.Series):  # no legs / empty frame
        return pd.Series(dtype=float, index=frame.index)
    return out.astype(float)
