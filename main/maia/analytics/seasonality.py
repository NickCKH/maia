"""Seasonality grade per season, from -100 (strong downward) to +100 (strong upward).
0 = no seasonal pattern.

Seasons (on the ticker's own trading days)
    season="month": 12 per year. Month m = the last close of month m-1 -> the last close of month m
                    (February = last business day of January -> last business day of February).
    season="half":  24 per year, labelled m.1 / m.2.
                    m.1 = the last close of month m-1 -> the last close on or before the 14th of m
                    m.2 = that mid-month close -> the last close of month m
    A season counts once its end date has passed. A boundary whose last close is more than
    `max_close_gap_days` before the boundary date is treated as missing (a data gap). Moves use the
    asset type's convention: % for prices, scaled differences (bp / pts) for rates and curves.

History
    The last `history_years` occurrences of each season, ending at the latest completed one. Each of
    the last `recent_years` counts `recent_weight` times (default: the last 5 years count double).
    n = years with data. History factor (applied to consistency, magnitude, benchmark):
    n >= 7 -> 1.0, 6 -> 0.9, 5 -> 0.8, 4 -> 0.6, 3 -> 0.4, 2 -> 0.2, fewer -> not graded.

Components, each signed -1..+1, then scaled to points:
    Consistency (±30) weighted net hit rate: (up weight - down weight) / total weight.
    Recency     (±20) last 3 years: 3 of 3 the same way -> ±1, 2 of 3 -> ±0.5, else 0. A missing
                      year counts as neither up nor down.
    Magnitude   (±20) ratio_y = season move / mean |season move| over all seasons of the same kind in
                      calendar year y (months for monthly, half-months for half-monthly; the trailing
                      year of seasons when year y has fewer than `denom_min_months` months of them).
                      Each year scores sign x ramp(|ratio|): <= 0.5 -> 0, 1.0 -> 0.5, >= 1.5 -> 1,
                      linear in between, so one huge year still counts as one year. Weighted mean.
    Benchmark   (±30) Magnitude's method on the leftover move: move - beta x benchmark move. beta
                      comes from overlapping 5-day returns over the 252 trading days ending at the
                      season's start close (no look-ahead; the window itself is excluded), shrunk
                      toward 0 when the fit is weak: beta x min(1, R^2 / beta_full_r2).
    Without a benchmark (none set, or the ticker is its own benchmark) the other three are rescaled
    to ±100.

Robustness
    Every season window is slid by each of `shifts` trading days (both ends) and re-graded with the
    same betas and denominators. robustness = share of the shifted windows whose grade keeps the
    base grade's sign with at least `robust_keep` of its size.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass

import numpy as np
import pandas as pd

from maia.universe import AssetType

COMPONENTS = ("consistency", "recency", "magnitude", "benchmark")
SEASONS = ("month", "half")
MID_DAY = 14  # the half-month boundary: the last close on or before this day of the month


@dataclass(frozen=True)
class SeasonParams:
    history_years: int = 10
    recent_years: int = 5
    recent_weight: float = 2.0
    recency_years: int = 3
    recency_scores: tuple[tuple[int, float], ...] = ((3, 1.0), (2, 0.5))
    weights: tuple[tuple[str, float], ...] = (
        ("consistency", 30.0), ("recency", 20.0), ("magnitude", 20.0), ("benchmark", 30.0))
    history_factor: tuple[tuple[int, float], ...] = (
        (7, 1.0), (6, 0.9), (5, 0.8), (4, 0.6), (3, 0.4), (2, 0.2))
    ratio_floor: float = 0.5
    ratio_full: float = 1.5
    denom_min_months: int = 6
    beta_lookback: int = 252
    beta_return_days: int = 5
    beta_full_r2: float | None = 0.25
    max_close_gap_days: int = 7
    bench_ffill_limit: int = 5
    shifts: tuple[int, ...] = (-2, -1, 1, 2)
    robust_keep: float = 0.5


@dataclass
class SeasonalityResult:
    summary: pd.DataFrame  # one row per period (1..12 or 1..24): grade, components, stats
    detail: pd.DataFrame   # one row per (year, period) inside the history window


# --- season calendar -----------------------------------------------------------------------------

def periods_per_year(season: str) -> int:
    if season not in SEASONS:
        raise ValueError(f"season must be one of {SEASONS}, got {season!r}")
    return 12 if season == "month" else 24


def period_month(season: str, period: int) -> int:
    return period if season == "month" else (period + 1) // 2


def period_half(season: str, period: int) -> int:
    """0 for a full month, else 1 (first half) or 2 (second half)."""
    return 0 if season == "month" else 2 - period % 2


def period_label(season: str, period: int) -> str:
    """'Jan' for a month, '1.1' / '1.2' for the halves of January."""
    if season == "month":
        return calendar.month_abbr[period]
    return f"{period_month(season, period)}.{period_half(season, period)}"


def period_of(season: str, month: int, half: int = 0) -> int:
    return month if season == "month" else (month - 1) * 2 + half


def current_half(day: pd.Timestamp | str | None = None) -> int:
    """The half-month period (1..24) a date falls in: days 1-14 -> m.1, 15th onwards -> m.2."""
    day = pd.Timestamp(day) if day is not None else pd.Timestamp.today()
    return period_of("half", day.month, 1 if day.day <= MID_DAY else 2)


def next_period(season: str, period: int) -> int:
    return period % periods_per_year(season) + 1


def season_end(season: str, year: int, period: int) -> pd.Timestamp:
    """Calendar date a season ends on (its closing boundary)."""
    month = period_month(season, period)
    if period_half(season, period) == 1:
        return pd.Timestamp(year=year, month=month, day=MID_DAY)
    return pd.Timestamp(year=year, month=month, day=calendar.monthrange(year, month)[1])


def season_start(season: str, year: int, period: int) -> pd.Timestamp:
    """Calendar date of the boundary a season starts from (the previous season's end)."""
    if period > 1:
        return season_end(season, year, period - 1)
    return season_end(season, year - 1, periods_per_year(season))


def boundary_positions(index: pd.DatetimeIndex, asof: pd.Timestamp, season: str = "month",
                       max_gap_days: int = 7) -> pd.DataFrame:
    """Every season boundary from the first data point up to `asof` (exclusive), in order:
    columns year, period, date (the boundary's calendar date) and pos (position in `index` of the
    last close on or before it; NaN when that close is more than `max_gap_days` old)."""
    cols = ["year", "period", "date", "pos"]
    if len(index) == 0:
        return pd.DataFrame(columns=cols)
    n = periods_per_year(season)
    rows = [(y, p, season_end(season, y, p)) for y in range(index[0].year - 1, asof.year + 1)
            for p in range(1, n + 1)]
    b = pd.DataFrame(rows, columns=["year", "period", "date"])
    b = b[b["date"] < asof].reset_index(drop=True)
    pos = index.searchsorted(b["date"].to_numpy(), side="right") - 1
    ok = pos >= 0
    gap = np.full(len(b), np.inf)
    gap[ok] = (b["date"].to_numpy()[ok] - index.to_numpy()[pos[ok]]) / np.timedelta64(1, "D")
    b["pos"] = np.where(ok & (gap <= max_gap_days), pos, np.nan)
    # Drop boundaries before the data starts (but keep the one just before the first close as a start)
    first_valid = b.index[b["date"] >= index[0]]
    if len(first_valid):
        b = b.loc[max(first_valid[0] - 1, 0):]
    return b.reset_index(drop=True)


def month_close_positions(index: pd.DatetimeIndex, asof: pd.Timestamp, max_gap_days: int = 7) -> pd.Series:
    """Position in `index` of each completed month's last close, keyed by monthly Period (NaN where a
    month has no usable close)."""
    b = boundary_positions(index, asof, "month", max_gap_days)
    if b.empty:
        return pd.Series(dtype=float, index=pd.PeriodIndex([], freq="M"))
    b = b[b["date"] >= index[0]]
    return pd.Series(b["pos"].to_numpy(dtype=float),
                     index=pd.PeriodIndex(b["date"], freq="M"))


def reference_years(asof: pd.Timestamp, season: str = "month") -> dict[int, int]:
    """{period: year of its latest completed occurrence} as of `asof`."""
    return {p: asof.year if season_end(season, asof.year, p) < asof else asof.year - 1
            for p in range(1, periods_per_year(season) + 1)}


# --- scoring helpers -----------------------------------------------------------------------------

def history_factor(n: int, p: SeasonParams) -> float:
    table = dict(p.history_factor)
    top = max(table)
    return table[top] if n >= top else table.get(n, 0.0)


def _move(atype: AssetType, start, end) -> np.ndarray:
    """Vectorised AssetType.move."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    if atype.change_mode == "pct":
        with np.errstate(divide="ignore", invalid="ignore"):
            out = (end / start - 1.0) * 100.0
        return np.where(start == 0, np.nan, out)
    return (end - start) * atype.diff_scale


def _at(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """arr[idx] with NaN for NaN / out-of-range positions."""
    out = np.full(len(idx), np.nan)
    ok = np.isfinite(idx)
    ok[ok] = (idx[ok] >= 0) & (idx[ok] < len(arr))
    out[ok] = arr[idx[ok].astype(int)]
    return out


def rolling_beta(price: np.ndarray, bench: np.ndarray, atype: AssetType, btype: AssetType,
                 p: SeasonParams) -> np.ndarray:
    """Beta of the ticker on the benchmark at every position, from overlapping k-day returns over the
    trailing `beta_lookback` positions (inclusive), shrunk by min(1, R^2 / beta_full_r2)."""
    k, n = p.beta_return_days, len(price)
    if n <= k:
        return np.full(n, np.nan)
    pad = np.full(k, np.nan)
    ra = pd.Series(_move(atype, np.r_[pad, price[:-k]], price))
    rb = pd.Series(_move(btype, np.r_[pad, bench[:-k]], bench))
    both = ra.notna() & rb.notna()
    ra, rb = ra.where(both), rb.where(both)
    minp = max(20, p.beta_lookback // 2)
    var = rb.rolling(p.beta_lookback, min_periods=minp).var()
    beta = ra.rolling(p.beta_lookback, min_periods=minp).cov(rb) / var.where(var > 0)
    if p.beta_full_r2:
        corr = ra.rolling(p.beta_lookback, min_periods=minp).corr(rb)
        beta = beta * (corr ** 2 / p.beta_full_r2).clip(upper=1.0)
    return beta.to_numpy()


def _denominator(moves: np.ndarray, years: np.ndarray, per_year: int, min_count: int) -> np.ndarray:
    """Mean |season move| of each season's calendar year, or of the trailing year of seasons
    (`per_year` of them) when the year has fewer than `min_count` seasons with data."""
    a = pd.Series(np.abs(moves))
    year_mean = a.groupby(years).transform("mean")
    year_count = a.groupby(years).transform("count")
    trailing = a.rolling(per_year, min_periods=min_count).mean()
    d = year_mean.where(year_count >= min_count, trailing)
    return d.where(d > 0).to_numpy()


def _ramp(ratio: np.ndarray, p: SeasonParams) -> np.ndarray:
    span = p.ratio_full - p.ratio_floor
    return np.sign(ratio) * np.clip((np.abs(ratio) - p.ratio_floor) / span, 0.0, 1.0)


def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x)
    return float(np.sum(x[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan


def _grade_month(g: pd.DataFrame, ref: int, p: SeasonParams, has_bench: bool) -> dict:
    """Grade one season (one month or half-month) from its yearly rows."""
    mv = g["move"].to_numpy(dtype=float)
    w = g["weight"].to_numpy(dtype=float)
    valid = np.isfinite(mv)
    n = int(valid.sum())
    hf = history_factor(n, p)
    out = {"n_years": n, "history_factor": hf}
    if hf <= 0:
        return {**out, **{c: np.nan for c in COMPONENTS}, "grade": np.nan}

    weights = dict(p.weights)
    consistency = _wmean(np.sign(mv), w)
    recent = mv[(g["year"].to_numpy() > ref - p.recency_years) & valid]
    ups, downs = int((recent > 0).sum()), int((recent < 0).sum())
    recency = dict(p.recency_scores).get(max(ups, downs), 0.0) * float(np.sign(ups - downs))
    magnitude = _wmean(_ramp(g["ratio"].to_numpy(dtype=float), p), w)
    bench = _wmean(_ramp(g["left_ratio"].to_numpy(dtype=float), p), w) if has_bench else np.nan

    pts = {
        "consistency": weights["consistency"] * consistency * hf,
        "recency": weights["recency"] * recency,
        "magnitude": weights["magnitude"] * (0.0 if np.isnan(magnitude) else magnitude) * hf,
        "benchmark": weights["benchmark"] * bench * hf if np.isfinite(bench) else np.nan,
    }
    used = [c for c in COMPONENTS if np.isfinite(pts[c])]
    scale = 100.0 / sum(weights[c] for c in used)
    return {**out, **pts, "grade": float(sum(pts[c] for c in used) * scale)}


def _grade(detail: pd.DataFrame, refs: dict[int, int], p: SeasonParams, has_bench: bool) -> pd.DataFrame:
    rows = {k: _grade_month(detail[detail["period"] == k], refs[k], p, has_bench) for k in refs}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("period")


# --- main entry ----------------------------------------------------------------------------------

def analyse(price: pd.Series, atype: AssetType, bench: pd.Series | None = None,
            btype: AssetType | None = None, asof: pd.Timestamp | str | None = None,
            params: SeasonParams | None = None, season: str = "month") -> SeasonalityResult:
    """Grade every season of one ticker (see the module docstring)."""
    p = params or SeasonParams()
    per_year = periods_per_year(season)
    asof = (pd.Timestamp(asof) if asof is not None else pd.Timestamp.today()).normalize()
    s = price.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[s.index <= asof]
    values = s.to_numpy(dtype=float)

    b_tab = boundary_positions(s.index, asof, season, p.max_close_gap_days)
    starts = b_tab["pos"].shift(1).to_numpy(dtype=float)[1:]
    ends = b_tab["pos"].to_numpy(dtype=float)[1:]
    years = b_tab["year"].to_numpy(dtype=int)[1:]
    periods = b_tab["period"].to_numpy(dtype=int)[1:]

    has_bench = bench is not None and btype is not None and bench.notna().any()
    if has_bench:
        b = bench.dropna()
        b = b[~b.index.duplicated(keep="last")].sort_index()
        b_al = b.reindex(s.index.union(b.index)).ffill(limit=p.bench_ffill_limit).reindex(s.index)
        b_al = b_al.to_numpy(dtype=float)
        beta = _at(rolling_beta(values, b_al, atype, btype, p), starts)
    else:
        beta = np.full(len(starts), np.nan)

    def raw(shift: int):
        st, en = starts + shift, ends + shift
        mv = _move(atype, _at(values, st), _at(values, en))
        mv = np.where(en > st, mv, np.nan)  # no close inside the season -> missing
        if not has_bench:
            nan = np.full(len(mv), np.nan)
            return mv, nan, nan
        bm = _move(btype, _at(b_al, st), _at(b_al, en))
        return mv, bm, mv - beta * bm

    min_count = max(1, round(p.denom_min_months * per_year / 12))
    mv0, bm0, lo0 = raw(0)
    denom = _denominator(mv0, years, per_year, min_count)
    left_denom = _denominator(lo0, years, per_year, min_count)
    refs = reference_years(asof, season)
    ref_col = np.array([refs[k] for k in periods], dtype=int)
    in_window = (years > ref_col - p.history_years) & (years <= ref_col)
    weight = np.where(years > ref_col - p.recent_years, p.recent_weight, 1.0)
    months = np.array([period_month(season, k) for k in periods], dtype=int)
    halves = np.array([period_half(season, k) for k in periods], dtype=int)

    def table(mv, bm, lo) -> pd.DataFrame:
        df = pd.DataFrame({
            "year": years, "period": periods, "month": months, "half": halves, "move": mv,
            "bench_move": bm, "beta": beta, "leftover": lo, "ratio": mv / denom, "left_ratio": lo / left_denom,
            "weight": weight,
        })
        return df[in_window].reset_index(drop=True)

    detail = table(mv0, bm0, lo0)
    summary = _grade(detail, refs, p, has_bench)

    # Robustness: re-grade with the windows slid by a few trading days.
    base = summary["grade"].astype(float)
    if p.shifts:
        shifted = pd.concat([_grade(table(*raw(k)), refs, p, has_bench)["grade"].rename(k) for k in p.shifts],
                            axis=1)
        same_sign = np.sign(shifted).eq(np.sign(base), axis=0)
        big_enough = shifted.abs().ge(p.robust_keep * base.abs(), axis=0)
        summary["robustness"] = (same_sign & big_enough).mean(axis=1).where(base.notna() & (base != 0))
        summary["grade_shift_min"] = shifted.min(axis=1)
        summary["grade_shift_max"] = shifted.max(axis=1)
    else:
        summary["robustness"] = summary["grade_shift_min"] = summary["grade_shift_max"] = np.nan

    summary = summary.join(_period_stats(detail, refs), how="left")
    summary.insert(0, "season", season)
    summary.insert(1, "month", [period_month(season, k) for k in summary.index])
    summary.insert(2, "half", [period_half(season, k) for k in summary.index])
    summary.insert(3, "label", [period_label(season, k) for k in summary.index])
    summary.insert(4, "direction", np.select([base > 0, base < 0], ["Up", "Down"], ""))
    return SeasonalityResult(summary=summary, detail=detail.assign(season=season))


def _period_stats(detail: pd.DataFrame, refs: dict[int, int]) -> pd.DataFrame:
    rows = {}
    for k in refs:
        g = detail[detail["period"] == k]
        mv, w = g["move"].to_numpy(dtype=float), g["weight"].to_numpy(dtype=float)
        last = g.loc[g["year"] == refs[k], "move"]
        beta = g["beta"].dropna()
        rows[k] = {
            "up_years": int((mv > 0).sum()),
            "down_years": int((mv < 0).sum()),
            "avg_move": _wmean(mv, w),
            "median_ratio": float(np.nanmedian(g["ratio"])) if g["ratio"].notna().any() else np.nan,
            "avg_leftover": _wmean(g["leftover"].to_numpy(dtype=float), w),
            "last_year": refs[k],
            "last_move": float(last.iloc[0]) if len(last) else np.nan,
            "beta": float(beta.iloc[-1]) if len(beta) else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# --- paths for charts ----------------------------------------------------------------------------

@dataclass
class SeasonPath:
    year: int
    dates: pd.DatetimeIndex  # the starting boundary's close, then every close in the season
    path: np.ndarray         # cumulative move from the starting close (0 at the start)
    partial: bool            # the season is still in progress


def season_paths(price: pd.Series, atype: AssetType, period: int, years: list[int] | None = None,
                 asof: pd.Timestamp | str | None = None, season: str = "month",
                 max_gap_days: int = 7) -> list[SeasonPath]:
    """Each year's path through one season: day 0 = the starting boundary's close, then every trading
    day up to the season end, as a cumulative move in the asset type's convention. Includes the
    current year's season while it is in progress (partial=True). `years` limits the completed years."""
    asof = (pd.Timestamp(asof) if asof is not None else pd.Timestamp.today()).normalize()
    s = price.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[s.index <= asof]
    if s.empty:
        return []
    out = []
    for year in sorted(set(s.index.year)):
        start, end = season_start(season, year, period), season_end(season, year, period)
        partial = bool(end >= asof)
        if (not partial and years is not None and year not in years) or start >= asof:
            continue
        before = s[s.index <= start]
        inside = s[(s.index > start) & (s.index <= end)]
        if before.empty or inside.empty or (start - before.index[-1]).days > max_gap_days:
            continue
        seg = pd.concat([before.iloc[-1:], inside])
        out.append(SeasonPath(year=year, dates=seg.index, path=_move(atype, seg.iloc[0], seg.to_numpy()),
                              partial=partial))
    return out
