"""Full data refresh triggered from the dashboard's Refresh button.

Runs the same pull as `maia refresh` (daily + 30min for every asset, then the signal tables) in a
background thread, so the page stays responsive while Bloomberg is queried. Only one refresh runs at
a time per server, whichever browser tab starts it. The page polls `status()`; when a run finishes,
`version` goes up and the page reloads its data (prices are re-read because the parquet files
changed).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

import pandas as pd

from maia import settings
from maia.data.refresh import refresh
from maia.signals.build import build_signals
from maia.universe import Universe

logger = logging.getLogger(__name__)


def full_refresh(universe: Universe, source_getter=None) -> dict:
    """Pull every frequency up to the latest bar, then rebuild the signal tables.
    Returns {freq: {"updated": n, "failed": [stems], "unavailable": bool}}."""
    summary = {}
    kwargs = {"source_getter": source_getter} if source_getter else {}
    for freq in settings.FREQUENCIES:
        logger.info("Dashboard refresh: pulling %s for %d assets", freq, len(universe.assets))
        res = refresh(universe, freq, **kwargs)
        status = res["status"]
        summary[freq] = {
            "updated": int((status == "updated").sum()),
            "failed": status.index[status.str.startswith("failed")].tolist(),
            "unavailable": bool(status.str.startswith("source unavailable").any()),
        }
    for freq in settings.FREQUENCIES:
        build_signals(universe, freq)
    return summary


class RefreshJob:
    def __init__(self, runner: Callable[[], dict] | None = None):
        self._runner = runner
        self._lock = threading.Lock()
        self._state = {"running": False, "started": None, "finished": None, "summary": None,
                       "error": None, "version": 0}

    def status(self) -> dict:
        with self._lock:
            return dict(self._state)

    def start(self, runner: Callable[[], dict] | None = None) -> bool:
        """Start a refresh unless one is already running. Returns True if this call started it."""
        run = runner or self._runner
        with self._lock:
            if self._state["running"]:
                return False
            self._state.update(running=True, started=pd.Timestamp.now(tz="UTC"), error=None)
        threading.Thread(target=self._work, args=(run,), name="maia-refresh", daemon=True).start()
        return True

    def _work(self, run: Callable[[], dict]) -> None:
        summary, error = None, None
        try:
            summary = run()
        except Exception as exc:  # noqa: BLE001 - report on the page instead of killing the thread
            logger.exception("Dashboard refresh failed")
            error = repr(exc)
        with self._lock:
            self._state.update(running=False, finished=pd.Timestamp.now(tz="UTC"), summary=summary,
                               error=error, version=self._state["version"] + 1)
        logger.info("Dashboard refresh finished: %s", error or summary)


def _default_runner() -> dict:
    from maia.dashboard.data_access import universe

    return full_refresh(universe())


JOB = RefreshJob(_default_runner)
