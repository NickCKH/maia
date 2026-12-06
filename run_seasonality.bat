@echo off
rem Double-click launcher: pulls the seasonality store from Bloomberg (11y daily), then grades every month.
rem Extra arguments pass through, e.g.  run_seasonality.bat --backfill   or   run_seasonality.bat --stems DXY
cd /d "%~dp0"
".venv\Scripts\python.exe" -m maia seasonality refresh %*
pause
