"""Dashboard Refresh button backend: background job + full refresh with a fake source."""

import threading
import time

import pandas as pd

from maia.dashboard.refresh_job import RefreshJob, full_refresh

from conftest import wave


def _wait(job, timeout=5.0):
    t = time.time()
    while job.status()["running"] and time.time() - t < timeout:
        time.sleep(0.01)
    return job.status()


def test_job_runs_once_at_a_time_and_bumps_version():
    gate = threading.Event()

    def slow():
        gate.wait(2)
        return {"daily": {"updated": 1, "failed": [], "unavailable": False}}

    job = RefreshJob(slow)
    assert job.start() is True
    assert job.status()["running"]
    assert job.start() is False  # a second click while running does not start another pull
    gate.set()
    state = _wait(job)
    assert not state["running"] and state["version"] == 1 and state["error"] is None
    assert state["summary"]["daily"]["updated"] == 1


def test_job_reports_errors():
    def boom():
        raise RuntimeError("no terminal")

    job = RefreshJob(boom)
    job.start()
    state = _wait(job)
    assert "no terminal" in state["error"] and state["version"] == 1


class FakeSource:
    def fetch_daily(self, tickers, field, start, end):
        return {t: wave(seed=1, start="2024-01-01") for t in tickers}

    def fetch_bars(self, ticker, interval, bar_type, start, end):
        return wave(n=100, seed=2, start="2025-01-02", freq="30min", tz="UTC")


def test_full_refresh_pulls_both_frequencies(universe, tmp_path, monkeypatch):
    from maia import settings
    from maia.data import store

    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    summary = full_refresh(universe, source_getter=lambda _: FakeSource())
    assert set(summary) == set(settings.FREQUENCIES)
    assert summary["daily"]["updated"] == len(universe.assets)
    assert not summary["30min"]["unavailable"]
    assert store.read_series("USDKRW", "30min").index.tz is not None
    assert store.signals_path("daily").exists() and store.signals_path("30min").exists()


def test_status_view():
    from maia.dashboard.app import create_app

    create_app()  # pages register themselves on an app
    from maia.dashboard.pages.screener import refresh_status_view

    now = pd.Timestamp.now(tz="UTC")
    base = {"running": False, "started": now, "finished": now, "error": None, "version": 1}
    assert refresh_status_view({**base, "summary": None}) == ""
    ok = refresh_status_view({**base, "summary": {"daily": {"updated": 3, "failed": [], "unavailable": False}}})
    assert ok.children.startswith("Updated")
    bad = refresh_status_view({**base, "summary": {"daily": {"updated": 0, "failed": [], "unavailable": True}}})
    assert bad.children == "Bloomberg unavailable"
    busy = refresh_status_view({**base, "running": True, "summary": None})
    assert busy.children.startswith("Refreshing")
