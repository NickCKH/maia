@echo off
rem Double-click launcher: pulls the Rates RV curve tenors from Bloomberg, then builds the clean curve panels.
rem Extra arguments pass through, e.g.  run_ratesrv.bat --backfill   or   run_ratesrv.bat --curves USD_SOFR
cd /d "%~dp0"
".venv\Scripts\python.exe" -m maia ratesrv refresh %*
pause
