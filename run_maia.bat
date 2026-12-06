@echo off
rem Double-click launcher: starts the maia dashboard from the project venv.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m maia serve %*
if errorlevel 1 pause
