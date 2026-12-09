@echo off
cd /d "%~dp0"
python app.py -u
if errorlevel 1 pause
