@echo off
rem One-time setup: installs the Python packages and reads the map data from your game files.
cd /d "%~dp0"
where python >nul 2>nul || (echo Python is not installed or not on PATH - see README step 1. & pause & exit /b 1)
echo Installing Python packages (this takes a few minutes the first time)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt || (echo Package install failed - see the message above. & pause & exit /b 1)
if exist "..\Data\Map" (
    echo Reading map data from ..\Data ...
    python bot\wzmaps.py export
    python bot\wz_items.py
) else (
    echo.
    echo No game Data folder found next to this folder - see README step 4.
    echo The bot still runs, but has to learn each map by walking it.
)
echo.
echo Setup done. Double-click start.bat to open the bot.
pause
