@echo off
setlocal
cd /d "%~dp0"

rem ---- create the virtual environment on first run ----
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo.
        echo ERROR: Python 3.10+ was not found. Install it from https://www.python.org/downloads/
        echo        and tick "Add python.exe to PATH" during setup.
        pause
        exit /b 1
    )
)

rem ---- install / update dependencies when requirements.txt changes ----
fc /b requirements.txt ".venv\requirements.installed" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies, this can take a few minutes the first time...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo ERROR: installing dependencies failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
    copy /y requirements.txt ".venv\requirements.installed" >nul
)

".venv\Scripts\python.exe" receiver.py %*
if errorlevel 1 pause
