"""Command line: `maia refresh`, `maia signals`, `maia seasonality`, `maia ratesrv`, `maia backtest`,
`maia serve` (or `python -m maia ...`)."""

from __future__ import annotations

import argparse
import logging
import threading
import webbrowser

import pandas as pd

from maia import settings
from maia.logging_setup import setup_logging

logger = logging.getLogger("maia.cli")


def _freqs(choice: str) -> list[str]:
    return list(settings.FREQUENCIES) if choice == "all" else [choice]


def cmd_refresh(args) -> int:
    from maia.data.refresh import refresh
    from maia.universe import load_universe

    setup_logging("refresh")
    universe = load_universe()
    for freq in _freqs(args.freq):
        logger.info("=== Refresh %s: %d assets ===", freq, len(args.stems or universe.assets))
        summary = refresh(universe, freq, backfill=args.backfill, stems=args.stems or None)
        with pd.option_context("display.width", 200, "display.max_rows", 1000):
            print(summary)
    if not args.no_signals:
        return cmd_signals(args)
    return 0


def cmd_signals(args) -> int:
    from maia.signals.build import build_signals
    from maia.universe import load_universe

    setup_logging("signals")
    universe = load_universe()
    for freq in _freqs(args.freq):
        df = build_signals(universe, freq)
        stale = df.loc[df["stale"], "stem"].tolist()
        scored = int(df["grade"].notna().sum())
        logger.info("%s: %d assets, %d graded, %d stale%s", freq, len(df), scored, len(stale),
                    f" {stale}" if stale else "")
    return 0


def cmd_seasonality(args) -> int:
    from maia.seasonality.build import build_seasonality, refresh_store
    from maia.seasonality.config import load_config
    from maia.universe import load_universe

    setup_logging("seasonality")
    universe = load_universe()
    cfg = load_config(universe)
    if args.action == "refresh":
        logger.info("=== Seasonality refresh: %d years of daily data ===", cfg.store_years)
        summary = refresh_store(universe, cfg, backfill=args.backfill, stems=args.stems or None,
                                data_dir=args.data_dir)
        with pd.option_context("display.width", 200, "display.max_rows", 1000):
            print(summary)
    build_seasonality(universe, cfg, data_dir=args.data_dir, asof=args.asof)
    return 0


def cmd_ratesrv(args) -> int:
    from maia.ratesrv.config import load_config
    from maia.ratesrv.data import build_curves, refresh_store
    from maia.ratesrv.fair import build_fair
    from maia.ratesrv.pca import build_pca
    from maia.universe import load_universe

    setup_logging("ratesrv")
    universe = load_universe()
    cfg = load_config(universe)
    curves = args.curves or None
    unknown = [c for c in curves or [] if c not in cfg.curves]
    if unknown:
        logger.error("Unknown curve(s) %s; configured: %s", unknown, list(cfg.curves))
        return 2
    with pd.option_context("display.width", 200, "display.max_rows", 1000):
        if args.action == "refresh":
            logger.info("=== Rates RV refresh: %d years of daily data ===", cfg.store_years)
            print(refresh_store(universe, cfg, backfill=args.backfill, curves=curves, data_dir=args.data_dir))
        for key, res in build_curves(cfg, curves=curves, data_dir=args.data_dir).items():
            print(f"\n{key}: {res.info}")
            print(res.qc)
    build_pca(cfg, curves=curves, data_dir=args.data_dir)
    build_fair(cfg, curves=curves, data_dir=args.data_dir)  # after PCA: the "pca" model reuses its output
    return 0


def cmd_backtest(args) -> int:
    """Run a backtest; missing data ends with a one-line message instead of a traceback."""
    try:
        return _backtest_flies(args) if args.strategy == "flies" else _backtest_psmmt(args)
    except ValueError as exc:
        hint = "maia ratesrv refresh" if args.strategy == "flies" else "maia refresh"
        logger.error("Backtest stopped: %s", exc)
        print(f"No data to backtest ({exc}). Pull it first with `{hint}` (needs a Bloomberg terminal).")
        return 1


def _backtest_psmmt(args) -> int:
    from pathlib import Path

    from maia.backtest.psmmt import SECTION_ORDER, BacktestParams, run_backtest, section_summary, with_lag
    from maia.backtest.report import usd, write_report
    from maia.data import store
    from maia.universe import load_universe

    setup_logging("backtest")
    universe = load_universe()
    prices = store.load_prices(universe, "daily")
    params = BacktestParams(years=args.years or 2.0, threshold=args.threshold, lag=args.lag, entry=args.entry,
                            drop=args.drop if args.drop > 0 else None)
    logger.info("=== PSMMT backtest: %gy, entry %s %g, drop %s, lag %d ===", params.years, params.entry,
                params.threshold, params.drop, params.lag)
    res = run_backtest(universe, prices, params)
    lagged = with_lag(res, params.lag + 1, universe, prices)
    out = Path(args.out) if args.out else settings.DATA_DIR / "backtests"
    rule = f"{params.entry}{params.threshold:g}" + (f"_drop{params.drop:g}" if params.drop else "")
    stem = f"psmmt_{res.end:%Y%m%d}_{rule}" + (f"_lag{params.lag}" if params.lag else "")
    path = write_report(res, out / f"{stem}.html", lagged)
    res.trades.to_parquet(out / f"{stem}_trades.parquet")
    res.daily().to_parquet(out / f"{stem}_daily.parquet")
    for s in SECTION_ORDER:
        r = section_summary(res, s)
        if r["assets"]:
            print(f"{s:20s} P&L {usd(r['total_pnl']):>12s} | {r['trades']:4d} trades | hit {r['hit_rate']:.0%} | "
                  f"avg Sharpe {r['avg_sharpe']:+.2f}")
    print(f"Report: {path}")
    if not args.no_open:
        webbrowser.open(path.resolve().as_uri())
    return 0


def _backtest_flies(args) -> int:
    from pathlib import Path

    from maia.backtest.flies import SCHEMES, FlyParams, prepare, sensitivity, simulate, summary
    from maia.backtest.fly_report import write_report
    from maia.backtest.report import usd
    from maia.ratesrv.config import load_config
    from maia.universe import load_universe

    setup_logging("backtest")
    cfg = load_config(load_universe())
    params = FlyParams(years=args.years or 5.0, z_entry=args.z, lag=args.lag,
                       max_half_life=args.half_life if args.half_life > 0 else None)
    logger.info("=== Forward-fly backtest: %gy, |score| >= %g, half-life <= %s, lag %d ===", params.years,
                params.z_entry, params.max_half_life, params.lag)
    data = prepare(cfg)
    res = simulate(data, params)
    lagged = simulate(data, FlyParams(**{**params.__dict__, "lag": params.lag + 1}))
    grid = None if args.no_grid else sensitivity(data, params)
    out = Path(args.out) if args.out else settings.DATA_DIR / "backtests"
    stem = f"flies_{res.end:%Y%m%d}_z{params.z_entry:g}_hl{params.max_half_life or 0:g}" + \
        (f"_lag{params.lag}" if params.lag else "")
    path = write_report(res, out / f"{stem}.html", lagged, grid)
    if len(res.trades):
        res.trades.to_parquet(out / f"{stem}_trades.parquet")
    for s in SCHEMES:
        m = summary(res, s)
        print(f"{s.upper():4s} {m['trades']:3d} trades | gross {usd(m['total_pnl']):>10s} | net@0.2bp "
              f"{usd(m['net@0.2bp']):>10s} | hit {m['hit_rate']:.0%}")
    print(f"Report: {path}")
    if not args.no_open:
        webbrowser.open(path.resolve().as_uri())
    return 0


def cmd_serve(args) -> int:
    from maia.dashboard.app import create_app

    setup_logging("app")
    app = create_app()
    url = f"http://{args.host}:{args.port}/"
    logger.info("Serving maia on %s", url)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="maia", description="maia asset screener")
    sub = p.add_subparsers(dest="cmd", required=True)

    freq_choices = [*settings.FREQUENCIES, "all"]
    r = sub.add_parser("refresh", help="Pull new data into the parquet store, then rebuild signals")
    r.add_argument("--freq", choices=freq_choices, default="all")
    r.add_argument("--backfill", action="store_true", help="Also fill history before the first saved point")
    r.add_argument("--stems", nargs="*", help="Only these asset stems")
    r.add_argument("--no-signals", action="store_true", help="Skip rebuilding signals afterwards")
    r.set_defaults(func=cmd_refresh)

    s = sub.add_parser("signals", help="Rebuild the signals tables from stored data")
    s.add_argument("--freq", choices=freq_choices, default="all")
    s.set_defaults(func=cmd_signals)

    z = sub.add_parser("seasonality", help="Seasonality store and grades (daily, separate store)")
    z.add_argument("action", choices=["refresh", "build"],
                   help="refresh = pull the seasonality store, then build; build = grade stored data only")
    z.add_argument("--backfill", action="store_true", help="Also fill history before the first saved point")
    z.add_argument("--stems", nargs="*", help="Only pull these stems (the build always grades everything)")
    z.add_argument("--asof", help="Grade as of this date (YYYY-MM-DD); default today")
    z.add_argument("--data-dir", help="Seasonality store folder (default data/seasonality)")
    z.set_defaults(func=cmd_seasonality)

    q = sub.add_parser("ratesrv", help="Rates RV curve store and clean curve panels (daily, separate store)")
    q.add_argument("action", choices=["refresh", "build"],
                   help="refresh = pull the curve tenors, then build; build = clean panels + rolling PCA from "
                        "stored data only")
    q.add_argument("--backfill", action="store_true", help="Also fill history before the first saved point")
    q.add_argument("--curves", nargs="*", help="Only these curves (default: all in config/ratesrv.yaml)")
    q.add_argument("--data-dir", help="Rates RV store folder (default data/ratesrv)")
    q.set_defaults(func=cmd_ratesrv)

    b = sub.add_parser("backtest", help="Backtest a signal and write a standalone HTML report (data/backtests)")
    b.add_argument("strategy", choices=["psmmt", "flies"],
                   help="psmmt = momentum grade >= threshold, trade the trend; flies = SOFR forward flies on NSS "
                        "residual z-scores, PCA- vs NSS-weighted")
    b.add_argument("--years", type=float, default=None,
                   help="Backtest window ending on the latest close (default: psmmt 2, flies 5)")
    b.add_argument("--z", type=float, default=5.0, help="flies: |z belly - z wings| needed to enter")
    b.add_argument("--half-life", type=float, default=15.0, help="flies: max half-life in days (0 = no filter)")
    b.add_argument("--no-grid", action="store_true", help="flies: skip the sensitivity grid")
    b.add_argument("--threshold", type=float, default=80.0, help="Momentum grade that opens a trade")
    b.add_argument("--entry", choices=["cross", "level"], default="cross",
                   help="cross = open when the grade crosses the threshold at a close; level = hold while above it")
    b.add_argument("--drop", type=float, default=10.0,
                   help="Cut when the grade falls this far below its peak since entry (0 = off)")
    b.add_argument("--lag", type=int, default=0, help="Closes between signal and execution (0 = same close)")
    b.add_argument("--out", help="Output folder (default data/backtests)")
    b.add_argument("--no-open", action="store_true", help="Do not open the report in the browser")
    b.set_defaults(func=cmd_backtest)

    v = sub.add_parser("serve", help="Run the dashboard")
    v.add_argument("--host", default=settings.SERVER_HOST)
    v.add_argument("--port", type=int, default=settings.SERVER_PORT)
    v.add_argument("--no-browser", action="store_true")
    v.add_argument("--debug", action="store_true", help="Dash dev tools (callback errors in the browser)")
    v.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    return args.func(args)
