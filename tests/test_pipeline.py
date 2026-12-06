"""Refresh -> store -> signals, end to end with a fake source (no Bloomberg)."""

import pandas as pd

from maia.data import store
from maia.data.refresh import refresh
from maia.signals.build import build_signals

from conftest import wave


class FakeSource:
    name = "fake"

    def __init__(self):
        self.daily_calls = []
        self.full = {"USDKRW Curncy": wave(seed=1, base=1300), "USOSFR2 Curncy": wave(seed=2, base=4),
                     "USOSFR10 Curncy": wave(seed=3, base=4.3)}

    def fetch_daily(self, tickers, field, start, end):
        self.daily_calls.append((tuple(tickers), start, end))
        return {t: s[(s.index >= start) & (s.index <= end)] for t, s in self.full.items() if t in tickers}

    def fetch_bars(self, ticker, interval, bar_type, start, end):
        s = wave(n=300, seed=4, start="2024-06-03", freq="30min", tz="UTC")
        return s[(s.index >= start) & (s.index <= end)]


def test_incremental_refresh_and_signals(universe, tmp_path):
    src = FakeSource()
    end = pd.Timestamp("2025-06-30")
    first = refresh(universe, "daily", start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2025-01-31"),
                    data_dir=tmp_path, source_getter=lambda _: src)
    assert (first["status"] == "updated").all()
    stored = store.read_series("USDKRW", "daily", tmp_path)
    assert stored.index.max() <= pd.Timestamp("2025-01-31")

    # second run only asks from the last stored date onwards
    refresh(universe, "daily", start=pd.Timestamp("2024-01-01"), end=end, data_dir=tmp_path,
            source_getter=lambda _: src)
    _, s, _ = src.daily_calls[-1]
    assert s == stored.index.max()
    assert store.read_series("USDKRW", "daily", tmp_path).index.max() > stored.index.max()

    refresh(universe, "30min", start=pd.Timestamp("2024-06-01"), end=pd.Timestamp("2024-07-01"),
            data_dir=tmp_path, source_getter=lambda _: src)
    assert store.read_series("USDKRW", "30min", tmp_path).index.tz is not None

    sig = build_signals(universe, "daily", data_dir=tmp_path)
    assert list(sig["stem"]) == universe.stems  # includes the synthetic USD_2s10s
    row = sig.set_index("stem").loc["USD_2s10s"]
    assert row["unit"] == "bp" and pd.notna(row["grade"])
    assert store.signals_path("daily", tmp_path).exists()

    intraday = build_signals(universe, "30min", data_dir=tmp_path)
    assert intraday.set_index("stem").loc["USDKRW", "z_6m"] == sig.set_index("stem").loc["USDKRW", "z_6m"]


def test_failing_source_is_skipped(universe, tmp_path):
    def broken(_):
        raise RuntimeError("no terminal")

    summary = refresh(universe, "daily", data_dir=tmp_path, source_getter=broken)
    assert summary["status"].str.startswith("source unavailable").all()


def test_freshness_flags_laggards():
    now = pd.Timestamp("2025-01-10")
    flags = store.freshness({"a": now, "b": now - pd.Timedelta(days=10), "c": None}, "daily")
    assert flags == {"a": False, "b": True, "c": True}
