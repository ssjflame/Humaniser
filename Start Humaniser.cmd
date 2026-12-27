@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if not errorlevel 1 (
  py -3.12 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    py -3.12 -B app\bootstrap.py %*
    if errorlevel 1 pause
    exit /b
  )
)
where python >nul 2>nul
if errorlevel 1 (
  echo Install Python 3.12 from https://www.python.org/downloads/ and try again.
  pause
  exit /b 1
)
python -B app\bootstrap.py %*
if errorlevel 1 (
  pause
  exit /b 1
)
