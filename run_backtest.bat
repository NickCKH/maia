@echo off
rem Double-click launcher: runs the PSMMT momentum backtest on the stored daily data and opens the HTML report.
rem Extra arguments pass through, e.g.  run_backtest.bat --years 3   or   run_backtest.bat --threshold 70
cd /d "%~dp0"
".venv\Scripts\python.exe" -m maia backtest psmmt %*
pause
