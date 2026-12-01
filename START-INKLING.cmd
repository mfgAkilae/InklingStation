@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.10+ nicht im PATH gefunden.
  pause
  exit /b 1
)
python run-station.py %*
endlocal
